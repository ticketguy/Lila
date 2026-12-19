/*
 * lila_inference.c — Provider-Neutral Pure-C11 Inference Interface & Backends
 *
 * Implements:
 *   1. Native ASI backend (wrapping LilaAsiBridge, zero changes to engine/asi)
 *   2. Generic OpenAI-compatible HTTP/HTTPS backend (local or hosted, optional API key)
 */

#include "lila_inference.h"
#include "lila_tls.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

/* ------------------------------------------------------------------------- */
/* 1. Shared JSON & <tool_call> Helpers                                      */
/* ------------------------------------------------------------------------- */

static size_t inf_json_escape(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return 0;
    if (!src) { dst[0] = '\0'; return 0; }
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 7 < cap; ++p) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20u) {
            int n = snprintf(dst + o, cap - o, "\\u%04x", (unsigned)c);
            if (n > 0) o += (size_t)n;
        } else {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
    return o;
}

static int inf_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int inf_json_get_string(const char *json, const char *key, char *out, size_t cap) {
    if (!json || !key || !out || cap == 0) return 0;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return 0;
    p++;

    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n':  out[i++] = '\n'; break;
                case 'r':  out[i++] = '\r'; break;
                case 't':  out[i++] = '\t'; break;
                case '"':  out[i++] = '"';  break;
                case '\\': out[i++] = '\\'; break;
                case '/':  out[i++] = '/';  break;
                case 'u': {
                    int h0 = inf_hex_val(p[1]), h1 = p[1] ? inf_hex_val(p[2]) : -1;
                    int h2 = (p[1] && p[2]) ? inf_hex_val(p[3]) : -1;
                    int h3 = (p[1] && p[2] && p[3]) ? inf_hex_val(p[4]) : -1;
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        unsigned cp = (unsigned)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        p += 4;
                        if (cp < 0x80u) {
                            out[i++] = (char)cp;
                        } else if (cp < 0x800u && i + 2 < cap) {
                            out[i++] = (char)(0xC0u | (cp >> 6));
                            out[i++] = (char)(0x80u | (cp & 0x3Fu));
                        } else if (i + 3 < cap) {
                            out[i++] = (char)(0xE0u | (cp >> 12));
                            out[i++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                            out[i++] = (char)(0x80u | (cp & 0x3Fu));
                        }
                    } else {
                        out[i++] = 'u';
                    }
                    break;
                }
                default:   out[i++] = *p;   break;
            }
            p++;
        } else {
            out[i++] = *p++;
        }
    }
    out[i] = '\0';
    return (*p == '"') ? 1 : (i > 0);
}

static int inf_json_get_int(const char *json, const char *key, int def_val) {
    if (!json || !key) return def_val;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return def_val;
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return def_val;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if ((*p >= '0' && *p <= '9') || *p == '-') return atoi(p);
    return def_val;
}

/* Extracts up to LILA_INFER_MAX_TOOL_CALLS <tool_call>...</tool_call> blocks */
static void extract_xml_tool_calls(char *text, LilaInferResult *res, uint64_t request_id) {
    if (!text || !res) return;
    const char *cursor = text;
    while (res->tool_call_count < LILA_INFER_MAX_TOOL_CALLS) {
        const char *open = strstr(cursor, "<tool_call>");
        const char *close = open ? strstr(open, "</tool_call>") : NULL;
        if (!open || !close) break;

        size_t blen = (size_t)(close - (open + 11));
        char body[4096];
        if (blen >= sizeof(body)) blen = sizeof(body) - 1;
        memcpy(body, open + 11, blen);
        body[blen] = '\0';

        LilaInferToolCall *tc = &res->tool_calls[res->tool_call_count];
        memset(tc, 0, sizeof(*tc));
        if (!inf_json_get_string(body, "tool", tc->tool, sizeof(tc->tool))) {
            (void)inf_json_get_string(body, "name", tc->tool, sizeof(tc->tool));
        }
        if (!inf_json_get_string(body, "target", tc->target, sizeof(tc->target))) {
            (void)inf_json_get_string(body, "path", tc->target, sizeof(tc->target));
        }
        (void)inf_json_get_string(body, "content", tc->content, sizeof(tc->content));
        if (!inf_json_get_string(body, "call_id", tc->call_id, sizeof(tc->call_id))) {
            (void)inf_json_get_string(body, "id", tc->call_id, sizeof(tc->call_id));
        }
        if (!tc->call_id[0] && request_id) {
            snprintf(tc->call_id, sizeof(tc->call_id), "asi-%016llx-%02d",
                     (unsigned long long)request_id, res->tool_call_count);
        }
        if (tc->tool[0]) {
            res->tool_call_count++;
        }
        cursor = close + 12;
    }

    if (res->tool_call_count > 0) {
        /* Strip raw <tool_call>...</tool_call> markup from display text */
        char *first = strstr(text, "<tool_call>");
        if (first) {
            *first = '\0';
            size_t len = strlen(text);
            while (len > 0 && (text[len - 1] == ' ' || text[len - 1] == '\n' || text[len - 1] == '\r')) {
                text[--len] = '\0';
            }
        }
    }
}

typedef void (*LilaStreamActionCb)(const char *tool, const char *target, const char *content, void *ctx);

typedef struct {
    LilaStreamActionCb cb;
    void              *ctx;
    char               line_buf[2048];
    size_t             line_len;
} StreamActionAcc;

static void stream_action_dispatch_line(StreamActionAcc *acc) {
    if (!acc || !acc->cb || acc->line_len < 9) return;
    acc->line_buf[acc->line_len] = '\0';
    if (strncmp(acc->line_buf, "ACTION: ", 8) != 0) return;

    const char *p = acc->line_buf + 8;
    while (*p == ' ' || *p == '\t') p++;

    char tool[64] = {0};
    size_t ti = 0;
    while (*p && *p != ' ' && *p != '\t' && ti + 1 < sizeof(tool)) {
        tool[ti++] = *p++;
    }
    tool[ti] = '\0';
    while (*p && *p != ' ' && *p != '\t') p++;
    if (!tool[0]) return;

    while (*p == ' ' || *p == '\t') p++;
    char target[256] = {0};
    size_t gi = 0;
    while (*p && *p != ' ' && *p != '\t' && gi + 1 < sizeof(target)) {
        target[gi++] = *p++;
    }
    target[gi] = '\0';
    while (*p && *p != ' ' && *p != '\t') p++;

    while (*p == ' ' || *p == '\t') p++;
    acc->cb(tool, target, p, acc->ctx);
}

static void stream_action_feed(StreamActionAcc *acc, const char *piece, size_t len) {
    if (!acc || !acc->cb || !piece || len == 0) return;
    for (size_t i = 0; i < len; ++i) {
        char c = piece[i];
        if (c == '\r') continue;
        if (c == '\n') {
            stream_action_dispatch_line(acc);
            acc->line_len = 0;
        } else if (acc->line_len + 1 < sizeof(acc->line_buf)) {
            acc->line_buf[acc->line_len++] = c;
        }
    }
}

static void stream_action_flush(StreamActionAcc *acc) {
    if (!acc || !acc->cb || acc->line_len == 0) return;
    stream_action_dispatch_line(acc);
    acc->line_len = 0;
}

/* ------------------------------------------------------------------------- */
/* 2. Native ASI Backend                                                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    LilaAsiBridge *bridge;
} AsiBackendImpl;

static int asi_vt_is_ready(const LilaInference *inf) {
    const AsiBackendImpl *im = (const AsiBackendImpl *)inf->impl;
    return (im && im->bridge) ? lila_asi_bridge_is_ready(im->bridge) : 0;
}

static void asi_vt_get_info(const LilaInference *inf, LilaInferInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    snprintf(out->provider, sizeof(out->provider), "asi");
    snprintf(out->endpoint, sizeof(out->endpoint), "local://liblila_asi.so");
    out->caps = LILA_INFER_CAP_STREAMING | LILA_INFER_CAP_PREFIX_CACHE | LILA_INFER_CAP_LOCAL;

    const AsiBackendImpl *im = (const AsiBackendImpl *)inf->impl;
    if (!im || !im->bridge) return;
    LilaAsiMeta meta;
    lila_asi_bridge_meta(im->bridge, &meta);
    out->ready = lila_asi_bridge_is_ready(im->bridge);
    out->has_asiv = meta.has_asiv;
    snprintf(out->engine_version, sizeof(out->engine_version), "%s", meta.engine_version);
    snprintf(out->model_name, sizeof(out->model_name), "%s", meta.model_name);
    out->cartridge_version = meta.cartridge_version;
    out->n_layers = meta.n_layers;
    out->hidden_size = meta.hidden_size;
    out->model_size_mb = meta.total_size_mb;
    out->prefix_cache_ready = meta.prefix_cache_ready;
}

static void asi_vt_set_transient(LilaInference *inf, const char *ctx_text) {
    AsiBackendImpl *im = (AsiBackendImpl *)inf->impl;
    if (im && im->bridge) lila_asi_bridge_set_transient_context(im->bridge, ctx_text);
}

typedef struct {
    LilaAsiTokenCallback orig_on_token;
    void                *orig_user_ctx;
    StreamActionAcc      action_acc;
} AsiStreamWrap;

static void asi_stream_wrap_cb(const char *utf8_piece, size_t len, void *user_ctx) {
    AsiStreamWrap *w = (AsiStreamWrap *)user_ctx;
    if (w->orig_on_token) w->orig_on_token(utf8_piece, len, w->orig_user_ctx);
    stream_action_feed(&w->action_acc, utf8_piece, len);
}

static int asi_vt_chat(
    LilaInference *inf,
    LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    LilaInferResult *out_res
) {
    AsiBackendImpl *im = (AsiBackendImpl *)inf->impl;
    if (!im || !im->bridge || !out_res || !out_res->text || out_res->text_cap < 32) return -1;

    uint32_t max_tok = params ? params->max_new_tokens : 0u;
    float temp = params ? params->temperature : 0.55f;
    LilaAsiGenStats st;
    memset(&st, 0, sizeof(st));

    const char *eff_prompt = user_text ? user_text : "";
    char *vis_prompt = NULL;
    if (params && params->image_base64 && params->image_base64[0]) {
        char desc[512];
        if (lila_asi_bridge_describe_image(im->bridge, params->image_base64, desc, sizeof(desc)) == 0 && desc[0]) {
            size_t vcap = strlen(desc) + strlen(eff_prompt) + 32u;
            vis_prompt = (char *)malloc(vcap);
            if (vis_prompt) {
                snprintf(vis_prompt, vcap, "[Visual Context]: %s\n%s", desc, eff_prompt);
                eff_prompt = vis_prompt;
            }
        }
    }

    AsiStreamWrap wrap;
    LilaAsiTokenCallback eff_cb = on_token;
    void *eff_ctx = user_ctx;
    if (params && params->on_stream_action) {
        memset(&wrap, 0, sizeof(wrap));
        wrap.orig_on_token = on_token;
        wrap.orig_user_ctx = user_ctx;
        wrap.action_acc.cb = params->on_stream_action;
        wrap.action_acc.ctx = params->stream_action_ctx;
        eff_cb = asi_stream_wrap_cb;
        eff_ctx = &wrap;
    }

    int rc = (params && params->parallel_worker == 1)
        ? lila_asi_bridge_chat_parallel(
            im->bridge, ctx, eff_prompt, max_tok, temp,
            cancel_flag, eff_cb, eff_ctx,
            out_res->text, out_res->text_cap, &st
        )
        : lila_asi_bridge_chat_ex(
            im->bridge, ctx, eff_prompt, max_tok, temp,
            cancel_flag, eff_cb, eff_ctx,
            out_res->text, out_res->text_cap, &st
        );
    free(vis_prompt);
    if (params && params->on_stream_action) {
        stream_action_flush(&wrap.action_acc);
    }
    out_res->prompt_tokens = st.prompt_tokens;
    out_res->gen_tokens    = st.gen_tokens;
    out_res->prefill_ms    = st.prefill_ms;
    out_res->decode_ms     = st.decode_ms;
    out_res->tok_per_sec   = st.tok_per_sec;
    out_res->prefix_reused = st.prefix_reused;
    out_res->cancelled     = st.cancelled;
    if (rc == 0) {
        extract_xml_tool_calls(out_res->text, out_res, params ? params->request_id : 0u);
        snprintf(out_res->finish_reason, sizeof(out_res->finish_reason), "%s",
                 out_res->tool_call_count > 0 ? "tool_calls" : (st.cancelled ? "cancelled" : "stop"));
    } else {
        snprintf(out_res->error, sizeof(out_res->error), "asi_generation_failed");
    }
    return rc;
}

static void asi_vt_destroy(LilaInference *inf) {
    if (!inf) return;
    AsiBackendImpl *im = (AsiBackendImpl *)inf->impl;
    if (im) {
        if (im->bridge) lila_asi_bridge_close(im->bridge);
        free(im);
    }
    free(inf);
}

static const LilaInferVTable k_asi_vt = {
    asi_vt_is_ready,
    asi_vt_get_info,
    asi_vt_set_transient,
    asi_vt_chat,
    asi_vt_destroy
};

LilaInference *lila_infer_open_asi(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap) {
    LilaAsiBridge *b = lila_asi_bridge_open(cfg, err_buf, err_cap);
    if (!b) return NULL;
    LilaInference *inf = (LilaInference *)calloc(1, sizeof(LilaInference));
    AsiBackendImpl *im = (AsiBackendImpl *)calloc(1, sizeof(AsiBackendImpl));
    if (!inf || !im) {
        free(inf); free(im);
        lila_asi_bridge_close(b);
        return NULL;
    }
    im->bridge = b;
    inf->vt = &k_asi_vt;
    inf->impl = im;
    return inf;
}

/* ------------------------------------------------------------------------- */
/* 3. Generic OpenAI-Compatible HTTP/HTTPS Backend                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    char     base_url[256];
    char     host[128];
    uint16_t port;
    int      use_tls;
    char     path[256];
    char     model[128];
    char     api_key[256];
    int      timeout_sec;
    int      is_local;
    char     transient_ctx[2048];
} OpenAiCompatImpl;

static int parse_endpoint_url(const char *url, const char *endpoint_sfx, int *out_tls, char *out_host, size_t hcap, uint16_t *out_port, char *out_path, size_t pcap) {
    if (!url || !url[0] || !endpoint_sfx) return -1;
    const char *p = url;
    int tls = 0;
    if (strncmp(p, "https://", 8) == 0) { tls = 1; p += 8; }
    else if (strncmp(p, "http://", 7) == 0) { tls = 0; p += 7; }
    else return -1;

    const char *slash = strchr(p, '/');
    size_t hlen = slash ? (size_t)(slash - p) : strlen(p);
    char hostport[160];
    if (hlen == 0 || hlen >= sizeof(hostport)) return -1;
    memcpy(hostport, p, hlen);
    hostport[hlen] = '\0';

    char *colon = strrchr(hostport, ':');
    uint16_t port = tls ? 443 : 80;
    if (colon) {
        *colon = '\0';
        int pv = atoi(colon + 1);
        if (pv <= 0 || pv > 65535) return -1;
        port = (uint16_t)pv;
    }
    snprintf(out_host, hcap, "%.127s", hostport);
    *out_tls = tls;
    *out_port = port;

    const char *raw_path = slash ? slash : "";
    char clean_path[200];
    snprintf(clean_path, sizeof(clean_path), "%.199s", raw_path);
    size_t plen = strlen(clean_path);
    while (plen > 0 && clean_path[plen - 1] == '/') clean_path[--plen] = '\0';

    size_t slen = strlen(endpoint_sfx);
    if (plen >= slen && strcmp(clean_path + plen - slen, endpoint_sfx) == 0) {
        snprintf(out_path, pcap, "%.255s", clean_path);
    } else if (plen == 0) {
        snprintf(out_path, pcap, "/v1%.40s", endpoint_sfx);
    } else {
        snprintf(out_path, pcap, "%.199s%.40s", clean_path, endpoint_sfx);
    }
    return 0;
}

static int oai_vt_is_ready(const LilaInference *inf) {
    const OpenAiCompatImpl *im = (const OpenAiCompatImpl *)inf->impl;
    return (im && im->host[0] && im->model[0]) ? 1 : 0;
}

static void oai_vt_get_info(const LilaInference *inf, LilaInferInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const OpenAiCompatImpl *im = (const OpenAiCompatImpl *)inf->impl;
    snprintf(out->provider, sizeof(out->provider), "openai_compat");
    snprintf(out->engine_version, sizeof(out->engine_version), "1.0");
    if (!im) return;
    snprintf(out->model_name, sizeof(out->model_name), "%s", im->model);
    snprintf(out->endpoint, sizeof(out->endpoint), "%.159s", im->base_url);
    out->ready = oai_vt_is_ready(inf);
    out->caps = LILA_INFER_CAP_STREAMING | LILA_INFER_CAP_NATIVE_TOOLS | (im->is_local ? LILA_INFER_CAP_LOCAL : 0u);
}

static void oai_vt_set_transient(LilaInference *inf, const char *ctx_text) {
    OpenAiCompatImpl *im = (OpenAiCompatImpl *)inf->impl;
    if (!im) return;
    if (ctx_text && ctx_text[0]) snprintf(im->transient_ctx, sizeof(im->transient_ctx), "%s", ctx_text);
    else im->transient_ctx[0] = '\0';
}

#ifndef _WIN32
typedef struct {
    int          sock;
    LilaTlsConn *tls;
} OaiConn;

static int http_conn_open(OaiConn *c, int use_tls, const char *host, uint16_t port, int timeout_sec, char *err, size_t ecap) {
    c->sock = -1;
    c->tls = NULL;
    if (use_tls) {
        c->tls = lila_tls_client_connect(host, port, timeout_sec, err, ecap);
        return c->tls ? 0 : -1;
    }
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%u", (unsigned)port);
    if (getaddrinfo(host, port_s, &hints, &res) != 0 || !res) {
        snprintf(err, ecap, "DNS resolve failed for %.80s", host);
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv;
        tv.tv_sec = timeout_sec > 0 ? timeout_sec : 120;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        snprintf(err, ecap, "TCP connect failed to %.80s:%u", host, (unsigned)port);
        return -1;
    }
    c->sock = fd;
    return 0;
}

static int oai_conn_open(OaiConn *c, const OpenAiCompatImpl *im, char *err, size_t ecap) {
    return http_conn_open(c, im->use_tls, im->host, im->port, im->timeout_sec, err, ecap);
}

static int oai_conn_write(OaiConn *c, const char *buf, int len) {
    if (c->tls) return lila_tls_write(c->tls, buf, len);
    int sent = 0;
    while (sent < len) {
        int n = (int)send(c->sock, buf + sent, (size_t)(len - sent), 0);
        if (n <= 0) return -1;
        sent += n;
    }
    return sent;
}

static int oai_conn_read(OaiConn *c, char *buf, int cap) {
    if (c->tls) return lila_tls_read(c->tls, buf, cap);
    return (int)recv(c->sock, buf, (size_t)cap, 0);
}

static void oai_conn_close(OaiConn *c) {
    if (c->tls) { lila_tls_close(c->tls); c->tls = NULL; }
    if (c->sock >= 0) { close(c->sock); c->sock = -1; }
}

typedef struct {
    char id[64];
    char name[64];
    char args[24576];
    size_t args_len;
} RawToolAcc;

typedef struct {
    int      in_body;
    int      blank_state;
    int      http_status;
    int      is_chunked;
    int      chunk_state; /* 0=hex, 1=sz_lf, 2=data, 3=end_cr, 4=end_lf, 5=done */
    size_t   chunk_rem;
    char     chunk_hdr[32];
    size_t   chunk_hdr_len;
    char     hdr_buf[2048];
    size_t   hdr_pos;
    char    *line;
    size_t   line_cap;
    size_t   lpos;
} HttpStreamDecoder;

typedef void (*HttpLineCb)(const char *line, void *ctx);

static int ci_has_sub(const char *hay, const char *needle) {
    if (!hay || !needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

static void http_dec_push_body_byte(HttpStreamDecoder *d, char ch, HttpLineCb cb, void *ctx) {
    if (ch == '\n') {
        d->line[d->lpos] = '\0';
        if (cb && d->lpos > 0) cb(d->line, ctx);
        d->lpos = 0;
    } else if (ch != '\r' && d->lpos + 1 < d->line_cap) {
        d->line[d->lpos++] = ch;
    }
}

static void http_dec_feed(HttpStreamDecoder *d, const char *buf, int n, HttpLineCb cb, void *ctx) {
    for (int i = 0; i < n; ++i) {
        char ch = buf[i];
        if (!d->in_body) {
            if (d->hdr_pos + 1 < sizeof(d->hdr_buf)) d->hdr_buf[d->hdr_pos++] = ch;
            if ((d->blank_state == 0 && ch == '\r') ||
                (d->blank_state == 1 && ch == '\n') ||
                (d->blank_state == 2 && ch == '\r') ||
                (d->blank_state == 3 && ch == '\n')) {
                d->blank_state++;
                if (d->blank_state == 4) {
                    d->in_body = 1;
                    d->hdr_buf[d->hdr_pos] = '\0';
                    (void)sscanf(d->hdr_buf, "HTTP/%*s %d", &d->http_status);
                    if (ci_has_sub(d->hdr_buf, "transfer-encoding:") && ci_has_sub(d->hdr_buf, "chunked")) {
                        d->is_chunked = 1;
                    }
                }
            } else {
                d->blank_state = (ch == '\r') ? 1 : 0;
            }
            continue;
        }
        if (!d->is_chunked) {
            http_dec_push_body_byte(d, ch, cb, ctx);
            continue;
        }
        switch (d->chunk_state) {
            case 0: /* reading hex size until \r or \n */
                if (ch == '\r') {
                    d->chunk_hdr[d->chunk_hdr_len] = '\0';
                    d->chunk_rem = (size_t)strtoul(d->chunk_hdr, NULL, 16);
                    d->chunk_hdr_len = 0;
                    d->chunk_state = 1;
                } else if (ch == '\n') {
                    d->chunk_hdr[d->chunk_hdr_len] = '\0';
                    d->chunk_rem = (size_t)strtoul(d->chunk_hdr, NULL, 16);
                    d->chunk_hdr_len = 0;
                    d->chunk_state = (d->chunk_rem == 0) ? 5 : 2;
                } else if (d->chunk_hdr_len + 1 < sizeof(d->chunk_hdr)) {
                    d->chunk_hdr[d->chunk_hdr_len++] = ch;
                }
                break;
            case 1: /* expecting \n after size \r */
                if (ch == '\n') d->chunk_state = (d->chunk_rem == 0) ? 5 : 2;
                break;
            case 2: /* reading chunk payload */
                http_dec_push_body_byte(d, ch, cb, ctx);
                if (d->chunk_rem > 0) d->chunk_rem--;
                if (d->chunk_rem == 0) d->chunk_state = 3;
                break;
            case 3: /* \r after chunk payload */
                if (ch == '\r') d->chunk_state = 4;
                else if (ch == '\n') d->chunk_state = 0;
                break;
            case 4: /* \n after chunk payload */
                d->chunk_state = 0;
                break;
            default:
                break;
        }
    }
}

typedef struct {
    LilaInferResult      *res;
    LilaAsiTokenCallback  on_token;
    void                 *user_ctx;
    LilaAsiTokenCallback  on_thought;
    void                 *thought_ctx;
    StreamActionAcc       action_acc;
    RawToolAcc            tacc[LILA_INFER_MAX_TOOL_CALLS];
    size_t                text_len;
    uint64_t              t_first_tok;
    int                   is_chunked;
} SseParseState;

static void parse_oai_sse_data(SseParseState *st, const char *data) {
    if (!data || !data[0] || strcmp(data, "[DONE]") == 0) return;

    /* Check delta.content */
    const char *dp = strstr(data, "\"delta\"");
    if (dp) {
        char *piece = (char *)malloc(24576);
        if (piece) {
            if ((inf_json_get_string(dp, "reasoning_content", piece, 24576) ||
                 inf_json_get_string(dp, "reasoning", piece, 24576)) && piece[0]) {
                size_t plen = strlen(piece);
                size_t cur = strlen(st->res->thought_summary);
                if (cur + 1 < sizeof(st->res->thought_summary)) {
                    size_t avail = sizeof(st->res->thought_summary) - 1 - cur;
                    size_t cp = plen < avail ? plen : avail;
                    memcpy(st->res->thought_summary + cur, piece, cp);
                    st->res->thought_summary[cur + cp] = '\0';
                }
                if (st->on_thought) st->on_thought(piece, plen, st->thought_ctx);
            }
            piece[0] = '\0';
            if (inf_json_get_string(dp, "content", piece, 24576) && piece[0]) {
                size_t plen = strlen(piece);
                if (st->text_len + plen + 1 < st->res->text_cap) {
                    memcpy(st->res->text + st->text_len, piece, plen + 1);
                    st->text_len += plen;
                }
                st->res->gen_tokens++;
                if (st->on_token) st->on_token(piece, plen, st->user_ctx);
                stream_action_feed(&st->action_acc, piece, plen);
            }
            free(piece);
        }

        /* Check delta.tool_calls */
        const char *tcp = strstr(dp, "\"tool_calls\"");
        if (tcp) {
            int idx = inf_json_get_int(tcp, "index", 0);
            if (idx >= 0 && idx < LILA_INFER_MAX_TOOL_CALLS) {
                RawToolAcc *ta = &st->tacc[idx];
                char id[64] = {0}, name[64] = {0};
                char *args = (char *)malloc(24576);
                if (inf_json_get_string(tcp, "id", id, sizeof(id)) && id[0] && !ta->id[0]) {
                    snprintf(ta->id, sizeof(ta->id), "%s", id);
                }
                if (inf_json_get_string(tcp, "name", name, sizeof(name)) && name[0] && !ta->name[0]) {
                    snprintf(ta->name, sizeof(ta->name), "%s", name);
                }
                if (args && inf_json_get_string(tcp, "arguments", args, 24576) && args[0]) {
                    size_t al = strlen(args);
                    if (ta->args_len + al + 1 < sizeof(ta->args)) {
                        memcpy(ta->args + ta->args_len, args, al + 1);
                        ta->args_len += al;
                    }
                }
                free(args);
            }
        }
    }

    char fr[24] = {0};
    if (inf_json_get_string(data, "finish_reason", fr, sizeof(fr)) && fr[0] && strcmp(fr, "null") != 0) {
        snprintf(st->res->finish_reason, sizeof(st->res->finish_reason), "%s", fr);
    }
}

static void on_oai_line(const char *line, void *ctx) {
    SseParseState *st = (SseParseState *)ctx;
    if (strncmp(line, "data:", 5) == 0) {
        if (st->t_first_tok == 0) st->t_first_tok = lila_hal_now_ms();
        const char *dp = line + 5;
        while (*dp == ' ') dp++;
        parse_oai_sse_data(st, dp);
    } else if (line[0] == '{' && st->text_len == 0) {
        char *full = (char *)malloc(24576);
        if (full && inf_json_get_string(line, "content", full, 24576) && full[0]) {
            snprintf(st->res->text, st->res->text_cap, "%s", full);
            st->text_len = strlen(st->res->text);
            if (st->on_token) st->on_token(st->res->text, st->text_len, st->user_ctx);
            stream_action_feed(&st->action_acc, st->res->text, st->text_len);
        }
        free(full);
    }
}

static int build_oai_request_body(
    const OpenAiCompatImpl *im,
    const LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    char *out_buf,
    size_t out_cap
) {
    char *esc = (char *)malloc(16384);
    if (!esc) return -1;

    size_t o = 0;
    o += (size_t)snprintf(out_buf + o, out_cap - o,
        "{\"model\":\"%s\",\"stream\":true,\"temperature\":%.2f",
        im->model, params ? params->temperature : 0.55f);
    if (strstr(im->host, "googleapis.com") || strstr(im->model, "gemini")) {
        o += (size_t)snprintf(out_buf + o, out_cap - o, ",\"reasoning_effort\":\"low\"");
    }
    if (params && params->max_new_tokens > 0) {
        o += (size_t)snprintf(out_buf + o, out_cap - o, ",\"max_tokens\":%u", params->max_new_tokens);
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, ",\"messages\":[");

    /* System prompt + optional transient telemetry */
    inf_json_escape(lila_personality_system_prompt(), esc, 16384);
    o += (size_t)snprintf(out_buf + o, out_cap - o, "{\"role\":\"system\",\"content\":\"%s", esc);
    if (im->transient_ctx[0]) {
        inf_json_escape(im->transient_ctx, esc, 16384);
        o += (size_t)snprintf(out_buf + o, out_cap - o, "\\n\\n%s", esc);
    }
    if (!params || params->enable_tools) {
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "\\n\\nIMPORTANT: Use the provided native function tools directly (do not print raw <tool_call> tags or dump full code in chat when asked to build/run/deliver something). "
            "You have real tools: host_open (open Windows/OS apps like File Explorer, URLs, or files), host_processes (inspect running host processes), "
            "web_search & web_fetch (live web search/fetch), capabilities_list (list all 12 C11 capabilities), devices_inspect (inspect host hardware/sensors AND all connected LilaHub devices), "
            "ui_control (summon/dismiss/tuck/untuck/close_drawer/toast/focus_tab/mute/unmute/start_highlight/highlight_region/annotate with 'x,y,w,h|label' for 'Show me' on-screen teaching overlay), "
            "Blue Knight LIVE OS & hands-free computer-use engine: ui_tree (fast in-process UI Automation returning visible elements with stable IDs {id:'el_1',role,name,x,y,w,h}), "
            "screen_observe (capture live screen/window PNG so you can visually see the user's screen), "
            "device_act (LIVE OS & paired-device input: local:click with 'el_N' element ID or 'x,y', local:double_click, local:right_click, local:move, local:drag x1,y1,x2,y2, local:type Unicode, local:key combos, local:scroll, local:clipboard_set, local:clipboard_get, local:batch for multi-step UI sequences e.g. 'focus:Brave | wait:100 | key:Ctrl+t | wait:80 | type:youtube.com | key:Enter' — ALWAYS prefer local:batch over 1 micro-action per turn), "
            "host_files (search/attach files or images across user folders or any custom path), host_control (LIVE hardware/window control: minimize_window, maximize_window, close_window, swap_window, list_windows, focus_window, volume, media, brightness), "
            "subagent_spawn / subagent_status / subagent_list / subagent_wait (spawn and wait on parallel background C11 subagents for multi-step research, coding, or verification), "
            "ask_user (pause and ask the user a clear question when blocked, an OS/app handler is not configured, or multiple approaches exist), "
            "sensa_media (inspect audio/video/image media via Sensa), "
            "device_sense (use local PC or paired device camera as external eyes [eyes:local, eyes:phone, eyes:phone_live, eyes:phone_stop], speakers as mouth [mouth:local, mouth:phone with text], mic as ears [ears:local, ears:phone], or list sensory devices). "
            "Internal agent controls: task_plan declares action steps and concrete observable expected outcomes before any action; task_verify compares the active expected outcome against fresh evidence using PASS: evidence or FAIL: reason. These controls are handled by the agent engine; never mix them with OS actions in the same tool batch. Prefer device_act local:invoke for UI elements exposing InvokePattern and local:uia_scroll for a supported ScrollPattern before coordinate input. Blue Knight Closed-Loop Rule: ALWAYS execute user actions directly using your tools (NEVER tell the user to press keys, click buttons, or do steps manually). "
            "Check-First Rule: Before opening any app, file, URL, or starting a task afresh, ALWAYS check if it is already open or available first (host_control(list_windows), host_processes, ui_tree, or host_files). If the app/window is already open, focus and reuse it (host_control(focus_window)) instead of launching a duplicate. "
            "NEVER guess with host_open when asked to interact with an open app or unfamiliar OS/device — Observe first (ui_tree + screen_observe), then Act (device_act by 'el_N' element ID or keys / host_control), then Verify before reporting completion. "
            "For music/media playback, prefer host_control(media_play_pause) or host_open(\\\"spotify\\\") / spotify: URI rather than opening open.spotify.com in a browser. Never repeat an action that already returned ok:true. "
            "Do NOT rush to the sandbox for standard live PC/OS actions (apps, volume, media, windows, clicking, typing, Island control — use host_control, host_open, device_act, ui_tree, ui_control directly). "
            "Each sandbox run spins up an isolated 1-for-1 ephemeral sandbox and cleans up afterward: use sandbox_write/sandbox_run ONLY to test code/apps/games (deliver via artifact_create), author a missing skill (skill_author -> skill_run name@host), or quarantine & scan untrusted online downloads/scripts for security/malware — and once verified safe in sandbox, immediately apply or use them on the host as intended. ");
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "\"}");

    /* Conversation history */
    if (ctx) {
        for (int i = 0; i < ctx->count && o + 4096 < out_cap; ++i) {
            inf_json_escape(ctx->turns[i].text, esc, 16384);
            o += (size_t)snprintf(out_buf + o, out_cap - o,
                ",{\"role\":\"%s\",\"content\":\"%s\"}",
                ctx->turns[i].is_user ? "user" : "assistant", esc);
        }
    }

    /* Current user turn (text or multimodal with base64 PNG) */
    inf_json_escape(user_text, esc, 16384);
    if (params && params->image_base64 && params->image_base64[0]) {
        const char *mime = (strncmp(params->image_base64, "/9j/", 4) == 0) ? "image/jpeg" : "image/png";
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            ",{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"%s\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:%s;base64,%s\"}}]}]",
            esc, mime, params->image_base64);
    } else {
        o += (size_t)snprintf(out_buf + o, out_cap - o, ",{\"role\":\"user\",\"content\":\"%s\"}]", esc);
    }

    /* OpenAI tools schema */
    if (!params || params->enable_tools) {
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            ",\"tools\":["
            "{\"type\":\"function\",\"function\":{\"name\":\"task_plan\",\"description\":\"Declare one sequential task step before any action; target=step description, content=concrete observable expected outcome.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}}, "
            "{\"type\":\"function\",\"function\":{\"name\":\"task_verify\",\"description\":\"Verify the active planned step against the latest evidence; target=one-based step number, content=PASS: specific observed evidence or FAIL: reason. Call alone, not with another action.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}}, "
            "{\"type\":\"function\",\"function\":{\"name\":\"host_control\",\"description\":\"Control host OS windows, media, volume, or brightness (target=minimize_window|maximize_window|close_window|swap_window|list_windows|focus_window|volume_set|volume_up|volume_down|volume_mute|media_next|media_prev|media_play_pause|brightness_set|brightness_up|brightness_down, content=window title or 0-100).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"host_open\",\"description\":\"Open a host OS app (e.g. 'explorer', 'notepad', 'calc'), URL, or file path on the user's machine.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"ui_tree\",\"description\":\"Inspect the live UI accessibility/window tree of the foreground or target window (target=foreground|uia|<window_title>), returning JSON elements {role,name,x,y,w,h} for precise clicking and verification.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"screen_observe\",\"description\":\"Capture the live host screen (target=full or window:<title>) so you can visually see what is on screen and verify actions.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"device_act\",\"description\":\"Perform a safe gated OS or paired-device action (target=local:click|local:double_click|local:right_click|local:move|local:drag|local:type|local:key|local:scroll|local:invoke|local:uia_scroll|local:clipboard_set|local:clipboard_get|local:batch|<device_id>:<action>, content=x,y,text, x1,y1,x2,y2 for drag, or pipe-separated sequence for local:batch e.g. 'focus:Brave | wait:100 | key:Ctrl+t | wait:80 | type:youtube.com | key:Enter'). Prefer local:batch for multi-step UI sequences instead of 1 micro-action per turn. Respects dry-run preview, Double-Esc kill switch, and human input priority.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"host_files\",\"description\":\"Search user folders (Downloads, Desktop, Documents, Pictures, Videos, Music) recursively or any custom path/drive (e.g. C:\\\\Workstation) for files/images (target=path or filename query, content=optional 'attach').\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"description\":\"Search the live web and return top results.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"web_fetch\",\"description\":\"Fetch and extract text from an http:// or https:// URL.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"ui_control\",\"description\":\"Control the Lila Island UI and Phone Companion (target=summon|dismiss|tuck|untuck|close_drawer|toast|focus_tab|mute|unmute|start_highlight|highlight_region|annotate|set_theme|set_palette|new_chat|send_to_companion|send_file_to_companion; content=message, tab system|hub|devices|capabilities|harness|tasks, region, 'x,y,w,h|label' for annotate 'Show me' teaching overlay, theme auto|dark|light, palette sandstone|turquoise|dahlia|burgundy|magnolia|mossy, message text, or PC file path to send to Phone Companion).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"devices_inspect\",\"description\":\"Inspect live host hardware, thermals, fans, battery, components, and all connected LilaHub devices.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"host_processes\",\"description\":\"List top running processes on the host OS.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"hub_cmd\",\"description\":\"Send a command to a paired device via LilaHub.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"device_sense\",\"description\":\"Use local PC or connected device camera as external eyes, speakers as mouth, or mic as ears (target=eyes:local|eyes:phone|eyes:phone_live|eyes:phone_stop|mouth:local|mouth:phone|ears:local|ears:phone|list, content=text to speak for mouth:*).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"artifact_create\",\"description\":\"Save a finished deliverable artifact for the user to open on Windows.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"sentinel_triage\",\"description\":\"Inspect live host CPU, RAM, disk, and health telemetry.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"capabilities_list\",\"description\":\"List all active and available C11 capabilities and tools.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"file_read\",\"description\":\"Read a local file.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"file_list\",\"description\":\"List files in a directory.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"file_search\",\"description\":\"Search workspace files for text (content) or list files (target dir).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"file_edit\",\"description\":\"Edit a workspace file using old\\n<<<REPLACE>>>\\nnew in content (requires owner approval).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"schedule_task\",\"description\":\"Schedule a background autonomous task (target=reminder|health_watch|file_watch|device_watch, content=target_or_message).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"skill_author\",\"description\":\"Skill Book: author and sandbox-verify a new reusable Python/sh skill (target=name or name:sh, content=script supporting --self-test).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"skill_run\",\"description\":\"Run a sandbox-verified skill (target=name for sandbox, or target=name@host to promote & run natively on the host OS device, content=optional arg).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"harness_diagnose\",\"description\":\"Inspect recent before/after change journal, verified skills, and live action status to diagnose root causes of any failure.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"skill_list\",\"description\":\"List the Skill Book protocol rules and all verified dynamic skills.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"subagent_spawn\",\"description\":\"Spawn a background C11 harness subagent (target=role name, content=task prompt). Returns subagent id immediately.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"subagent_status\",\"description\":\"Check status and result of a spawned subagent (target=subagent id like sa_1).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"subagent_list\",\"description\":\"List all spawned C11 harness subagents and their statuses.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"subagent_wait\",\"description\":\"Wait for one or all active background subagents to finish or block and return their verified results/questions (target=subagent_id or 'all', content=optional timeout_ms).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"ask_user\",\"description\":\"Pause and ask the user a clear clarifying question when blocked, an OS/app handler is not configured, or multiple approaches exist (target=question, content=optional comma-separated options).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"sensa_media\",\"description\":\"Inspect audio/video/image media file or URL using Sensa media kernels.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"sandbox_write\",\"description\":\"Write a file inside Lila's isolated sandbox directory (only for coding, building apps/games, skill authoring, or quarantining untrusted downloads).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"sandbox_run\",\"description\":\"Run a command inside Lila's isolated sandbox directory (only for testing code, verifying builds, or security-scanning untrusted downloads — never for opening PC apps/files).\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}}"
            "]");
    }

    o += (size_t)snprintf(out_buf + o, out_cap - o, "}");
    free(esc);
    return (int)o;
}
#endif

static int oai_vt_chat(
    LilaInference *inf,
    LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    LilaInferResult *out_res
) {
    OpenAiCompatImpl *im = (OpenAiCompatImpl *)inf->impl;
    if (!im || !user_text || !out_res || !out_res->text || out_res->text_cap < 32) return -1;
    out_res->text[0] = '\0';

#ifdef _WIN32
    (void)ctx; (void)params; (void)cancel_flag; (void)on_token; (void)user_ctx;
    snprintf(out_res->error, sizeof(out_res->error), "openai_compat_posix_only");
    return -1;
#else
    uint64_t t0 = lila_hal_now_ms();
    char *body = (char *)malloc(2097152);
    char *hdr  = (char *)malloc(4096);
    if (!body || !hdr) { free(body); free(hdr); return -1; }

    int blen = build_oai_request_body(im, ctx, user_text, params, body, 2097152);
    if (blen <= 0) { free(body); free(hdr); return -1; }

    char auth_hdr[320] = {0};
    if (im->api_key[0]) {
        snprintf(auth_hdr, sizeof(auth_hdr), "Authorization: Bearer %s\r\n", im->api_key);
    }
    int hlen = snprintf(hdr, 4096,
        "POST %s HTTP/1.1\r\n"
        "Host: %s:%u\r\n"
        "%s"
        "Content-Type: application/json\r\n"
        "Accept: text/event-stream\r\n"
        "Content-Length: %d\r\n"
        "Connection: close\r\n\r\n",
        im->path, im->host, (unsigned)im->port, auth_hdr, blen);

    OaiConn conn;
    if (oai_conn_open(&conn, im, out_res->error, sizeof(out_res->error)) != 0) {
        free(body); free(hdr);
        return -1;
    }
    if (oai_conn_write(&conn, hdr, hlen) < 0 || oai_conn_write(&conn, body, blen) < 0) {
        snprintf(out_res->error, sizeof(out_res->error), "http_write_failed");
        oai_conn_close(&conn);
        free(body); free(hdr);
        return -1;
    }
    free(body);
    free(hdr);

    SseParseState *st = (SseParseState *)calloc(1, sizeof(SseParseState));
    HttpStreamDecoder *dec = (HttpStreamDecoder *)calloc(1, sizeof(HttpStreamDecoder));
    char *line = (char *)malloc(65536);
    if (!st || !dec || !line) {
        free(st); free(dec); free(line);
        oai_conn_close(&conn);
        return -1;
    }
    st->res = out_res;
    st->on_token = on_token;
    st->user_ctx = user_ctx;
    st->on_thought = params ? params->on_thought : NULL;
    st->thought_ctx = params ? params->thought_ctx : NULL;
    if (params && params->on_stream_action) {
        st->action_acc.cb = params->on_stream_action;
        st->action_acc.ctx = params->stream_action_ctx;
    }
    dec->line = line;
    dec->line_cap = 65536;

    char chunk[2048];
    while (!(cancel_flag && *cancel_flag)) {
        int n = oai_conn_read(&conn, chunk, sizeof(chunk));
        if (n <= 0) break;
        http_dec_feed(dec, chunk, n, on_oai_line, st);
    }
    stream_action_flush(&st->action_acc);
    int http_status = dec->http_status;
    uint64_t t_first_tok = st->t_first_tok;
    free(line);
    free(dec);
    oai_conn_close(&conn);

    if (cancel_flag && *cancel_flag) {
        out_res->cancelled = 1;
        snprintf(out_res->finish_reason, sizeof(out_res->finish_reason), "cancelled");
    }
    if (http_status >= 400 || http_status == 0) {
        snprintf(out_res->error, sizeof(out_res->error), "http_status_%d", http_status);
        free(st);
        return -1;
    }

    /* Normalize accumulated native tool_calls */
    for (int i = 0; i < LILA_INFER_MAX_TOOL_CALLS; ++i) {
        if (!st->tacc[i].name[0]) continue;
        LilaInferToolCall *tc = &out_res->tool_calls[out_res->tool_call_count];
        snprintf(tc->tool, sizeof(tc->tool), "%s", st->tacc[i].name);
        if (st->tacc[i].id[0]) {
            snprintf(tc->call_id, sizeof(tc->call_id), "%s", st->tacc[i].id);
        } else if (params && params->request_id) {
            snprintf(tc->call_id, sizeof(tc->call_id), "native-%016llx-%02d",
                     (unsigned long long)params->request_id, out_res->tool_call_count);
        }
        if (!inf_json_get_string(st->tacc[i].args, "target", tc->target, sizeof(tc->target))) {
            if (!inf_json_get_string(st->tacc[i].args, "path", tc->target, sizeof(tc->target))) {
                (void)inf_json_get_string(st->tacc[i].args, "file", tc->target, sizeof(tc->target));
            }
        }
        if (!inf_json_get_string(st->tacc[i].args, "content", tc->content, sizeof(tc->content))) {
            (void)inf_json_get_string(st->tacc[i].args, "code", tc->content, sizeof(tc->content));
        }
        out_res->tool_call_count++;
    }
    free(st);

    /* Fallback if model emitted <tool_call>...</tool_call> inside text */
    if (out_res->tool_call_count == 0) {
        extract_xml_tool_calls(out_res->text, out_res, params ? params->request_id : 0u);
    }

    uint64_t t_end = lila_hal_now_ms();
    out_res->prefill_ms = (double)((t_first_tok > t0) ? (t_first_tok - t0) : (t_end - t0));
    out_res->decode_ms  = (double)((t_first_tok > 0 && t_end > t_first_tok) ? (t_end - t_first_tok) : 1);
    out_res->tok_per_sec = (out_res->gen_tokens > 0) ? ((double)out_res->gen_tokens * 1000.0 / out_res->decode_ms) : 0.0;

    if (ctx) {
        lila_context_push(ctx, 1, user_text);
        if (out_res->text[0]) lila_context_push(ctx, 0, out_res->text);
    }
    return 0;
#endif
}

static void oai_vt_destroy(LilaInference *inf) {
    if (!inf) return;
    free(inf->impl);
    free(inf);
}

static const LilaInferVTable k_oai_vt = {
    oai_vt_is_ready,
    oai_vt_get_info,
    oai_vt_set_transient,
    oai_vt_chat,
    oai_vt_destroy
};

LilaInference *lila_infer_open_openai_compat(const LilaOpenAiCompatConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg || !cfg->base_url || !cfg->base_url[0] || !cfg->model || !cfg->model[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "base_url and model are required");
        return NULL;
    }
    OpenAiCompatImpl *im = (OpenAiCompatImpl *)calloc(1, sizeof(OpenAiCompatImpl));
    LilaInference *inf = (LilaInference *)calloc(1, sizeof(LilaInference));
    if (!im || !inf) { free(im); free(inf); return NULL; }

    if (parse_endpoint_url(cfg->base_url, "/chat/completions", &im->use_tls, im->host, sizeof(im->host), &im->port, im->path, sizeof(im->path)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid base_url (expected http:// or https://)");
        free(im); free(inf);
        return NULL;
    }
    snprintf(im->base_url, sizeof(im->base_url), "%s", cfg->base_url);
    snprintf(im->model, sizeof(im->model), "%s", cfg->model);
    if (cfg->api_key && cfg->api_key[0]) snprintf(im->api_key, sizeof(im->api_key), "%s", cfg->api_key);
    im->timeout_sec = (cfg->timeout_sec > 0) ? cfg->timeout_sec : 120;
    im->is_local = (strcmp(im->host, "127.0.0.1") == 0 || strcmp(im->host, "localhost") == 0 || strcmp(im->host, "::1") == 0);

    inf->vt = &k_oai_vt;
    inf->impl = im;
    return inf;
}

/* ------------------------------------------------------------------------- */
/* 3b. Direct Anthropic / Claude Backend (/v1/messages)                      */
/* ------------------------------------------------------------------------- */

typedef struct {
    char     base_url[256];
    char     host[128];
    uint16_t port;
    int      use_tls;
    char     path[256];
    char     model[128];
    char     api_key[256];
    char     anthropic_version[32];
    int      timeout_sec;
    int      is_local;
    char     transient_ctx[2048];
} AnthropicImpl;

static int ant_vt_is_ready(const LilaInference *inf) {
    const AnthropicImpl *im = (const AnthropicImpl *)inf->impl;
    return (im && im->host[0] && im->model[0]) ? 1 : 0;
}

static void ant_vt_get_info(const LilaInference *inf, LilaInferInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const AnthropicImpl *im = (const AnthropicImpl *)inf->impl;
    snprintf(out->provider, sizeof(out->provider), "anthropic");
    snprintf(out->engine_version, sizeof(out->engine_version), "1.0");
    if (!im) return;
    snprintf(out->model_name, sizeof(out->model_name), "%s", im->model);
    snprintf(out->endpoint, sizeof(out->endpoint), "%.159s", im->base_url);
    out->ready = ant_vt_is_ready(inf);
    out->caps = LILA_INFER_CAP_STREAMING | LILA_INFER_CAP_NATIVE_TOOLS | (im->is_local ? LILA_INFER_CAP_LOCAL : 0u);
}

static void ant_vt_set_transient(LilaInference *inf, const char *ctx_text) {
    AnthropicImpl *im = (AnthropicImpl *)inf->impl;
    if (!im) return;
    if (ctx_text && ctx_text[0]) snprintf(im->transient_ctx, sizeof(im->transient_ctx), "%s", ctx_text);
    else im->transient_ctx[0] = '\0';
}

#ifndef _WIN32
typedef struct {
    LilaInferResult      *res;
    LilaAsiTokenCallback  on_token;
    void                 *user_ctx;
    LilaAsiTokenCallback  on_thought;
    void                 *thought_ctx;
    StreamActionAcc       action_acc;
    RawToolAcc            tacc[LILA_INFER_MAX_TOOL_CALLS];
    int                   cur_tool_idx;
    size_t                text_len;
    uint64_t              t_first_tok;
} AntSseState;

static void parse_ant_sse_data(AntSseState *st, const char *data) {
    if (!data || !data[0]) return;
    char etype[48] = {0};
    (void)inf_json_get_string(data, "type", etype, sizeof(etype));

    if (strcmp(etype, "content_block_start") == 0) {
        const char *cb = strstr(data, "\"content_block\"");
        if (cb && strstr(cb, "\"tool_use\"")) {
            for (int i = 0; i < LILA_INFER_MAX_TOOL_CALLS; ++i) {
                if (!st->tacc[i].name[0]) {
                    (void)inf_json_get_string(cb, "id", st->tacc[i].id, sizeof(st->tacc[i].id));
                    (void)inf_json_get_string(cb, "name", st->tacc[i].name, sizeof(st->tacc[i].name));
                    st->cur_tool_idx = i;
                    break;
                }
            }
        }
    } else if (strcmp(etype, "content_block_delta") == 0) {
        const char *dp = strstr(data, "\"delta\"");
        if (dp) {
            char dtype[32] = {0};
            (void)inf_json_get_string(dp, "type", dtype, sizeof(dtype));
            if (strcmp(dtype, "thinking_delta") == 0) {
                char *piece = (char *)malloc(24576);
                if (piece) {
                    if (inf_json_get_string(dp, "thinking", piece, 24576) && piece[0]) {
                        size_t plen = strlen(piece);
                        size_t cur = strlen(st->res->thought_summary);
                        if (cur + 1 < sizeof(st->res->thought_summary)) {
                            size_t avail = sizeof(st->res->thought_summary) - 1 - cur;
                            size_t cp = plen < avail ? plen : avail;
                            memcpy(st->res->thought_summary + cur, piece, cp);
                            st->res->thought_summary[cur + cp] = '\0';
                        }
                        if (st->on_thought) st->on_thought(piece, plen, st->thought_ctx);
                    }
                    free(piece);
                }
            } else if (strcmp(dtype, "text_delta") == 0) {
                char *piece = (char *)malloc(24576);
                if (piece) {
                    if (inf_json_get_string(dp, "text", piece, 24576) && piece[0]) {
                        size_t plen = strlen(piece);
                        if (st->text_len + plen + 1 < st->res->text_cap) {
                            memcpy(st->res->text + st->text_len, piece, plen + 1);
                            st->text_len += plen;
                        }
                        st->res->gen_tokens++;
                        if (st->on_token) st->on_token(piece, plen, st->user_ctx);
                        stream_action_feed(&st->action_acc, piece, plen);
                    }
                    free(piece);
                }
            } else if (strcmp(dtype, "input_json_delta") == 0 &&
                       st->cur_tool_idx >= 0 && st->cur_tool_idx < LILA_INFER_MAX_TOOL_CALLS) {
                char *pj = (char *)malloc(24576);
                if (pj) {
                    if (inf_json_get_string(dp, "partial_json", pj, 24576) && pj[0]) {
                        RawToolAcc *ta = &st->tacc[st->cur_tool_idx];
                        size_t pl = strlen(pj);
                        if (ta->args_len + pl + 1 < sizeof(ta->args)) {
                            memcpy(ta->args + ta->args_len, pj, pl + 1);
                            ta->args_len += pl;
                        }
                    }
                    free(pj);
                }
            }
        }
    } else if (strcmp(etype, "content_block_stop") == 0) {
        st->cur_tool_idx = -1;
    } else if (strcmp(etype, "message_delta") == 0) {
        char sr[24] = {0};
        if (inf_json_get_string(data, "stop_reason", sr, sizeof(sr)) && sr[0]) {
            snprintf(st->res->finish_reason, sizeof(st->res->finish_reason), "%s", sr);
        }
    }
}

static void on_ant_line(const char *line, void *ctx) {
    AntSseState *st = (AntSseState *)ctx;
    if (strncmp(line, "data:", 5) == 0) {
        if (st->t_first_tok == 0) st->t_first_tok = lila_hal_now_ms();
        const char *dp = line + 5;
        while (*dp == ' ') dp++;
        parse_ant_sse_data(st, dp);
    }
}

static int build_ant_request_body(
    const AnthropicImpl *im,
    const LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    char *out_buf,
    size_t out_cap
) {
    char *esc = (char *)malloc(16384);
    if (!esc) return -1;

    uint32_t max_tok = (params && params->max_new_tokens > 0) ? params->max_new_tokens : 4096u;
    size_t o = 0;
    o += (size_t)snprintf(out_buf + o, out_cap - o,
        "{\"model\":\"%s\",\"max_tokens\":%u,\"stream\":true,\"temperature\":%.2f",
        im->model, max_tok, params ? params->temperature : 0.55f);

    inf_json_escape(lila_personality_system_prompt(), esc, 16384);
    o += (size_t)snprintf(out_buf + o, out_cap - o, ",\"system\":\"%s", esc);
    if (im->transient_ctx[0]) {
        inf_json_escape(im->transient_ctx, esc, 16384);
        o += (size_t)snprintf(out_buf + o, out_cap - o, "\\n\\n%s", esc);
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "\",\"messages\":[");

    int first = 1;
    if (ctx) {
        for (int i = 0; i < ctx->count && o + 4096 < out_cap; ++i) {
            inf_json_escape(ctx->turns[i].text, esc, 16384);
            o += (size_t)snprintf(out_buf + o, out_cap - o,
                "%s{\"role\":\"%s\",\"content\":\"%s\"}",
                first ? "" : ",", ctx->turns[i].is_user ? "user" : "assistant", esc);
            first = 0;
        }
    }
    inf_json_escape(user_text, esc, 16384);
    if (params && params->image_base64 && params->image_base64[0]) {
        const char *mime = (strncmp(params->image_base64, "/9j/", 4) == 0) ? "image/jpeg" : "image/png";
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"%s\",\"data\":\"%s\"}},"
            "{\"type\":\"text\",\"text\":\"%s\"}]}]",
            first ? "" : ",", mime, params->image_base64, esc);
    } else {
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"role\":\"user\",\"content\":\"%s\"}]",
            first ? "" : ",", esc);
    }

    if (!params || params->enable_tools) {
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            ",\"tools\":["
            "{\"name\":\"task_plan\",\"description\":\"Declare one sequential task step before any action; target=step description, content=concrete observable expected outcome.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}, "
            "{\"name\":\"task_verify\",\"description\":\"Verify the active planned step against fresh evidence; target=one-based step number, content=PASS: specific observed evidence or FAIL: reason. Call alone, not with another action.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}}, "
            "{\"name\":\"sandbox_write\",\"description\":\"Write a file inside Lila's isolated sandbox directory.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"sandbox_run\",\"description\":\"Run a command inside Lila's isolated sandbox directory.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"artifact_create\",\"description\":\"Save a finished deliverable artifact for the user to open on Windows.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"sentinel_triage\",\"description\":\"Inspect live host CPU, RAM, disk, and health telemetry.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"file_read\",\"description\":\"Read a local file.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"file_list\",\"description\":\"List files in a directory.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"hub_cmd\",\"description\":\"Send a command to a paired device via LilaHub.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"host_open\",\"description\":\"Open a host OS app (e.g. 'explorer', 'notepad', 'calc'), URL, or file path on the user's machine.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"host_processes\",\"description\":\"List top running processes on the host OS.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"web_search\",\"description\":\"Search the live web and return top results.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"web_fetch\",\"description\":\"Fetch and extract text from an http:// or https:// URL.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"capabilities_list\",\"description\":\"List all active and available C11 capabilities and tools.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"devices_inspect\",\"description\":\"Inspect live host hardware, thermals, fans, battery, components, and all connected LilaHub devices.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"file_search\",\"description\":\"Search workspace files for text (content) or list files (target dir).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}},"
            "{\"name\":\"file_edit\",\"description\":\"Edit a workspace file using old\\n<<<REPLACE>>>\\nnew in content (requires owner approval).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"schedule_task\",\"description\":\"Schedule a background autonomous task (target=reminder|health_watch|file_watch|device_watch, content=target_or_message).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"ui_control\",\"description\":\"Control the Lila Island UI and Phone Companion (target=summon|dismiss|tuck|untuck|close_drawer|toast|focus_tab|mute|unmute|start_highlight|highlight_region|annotate|set_theme|set_palette|new_chat|send_to_companion|send_file_to_companion; content=message, tab system|hub|devices|capabilities|harness|tasks, region, 'x,y,w,h|label' for annotate 'Show me' teaching overlay, theme auto|dark|light, palette sandstone|turquoise|dahlia|burgundy|magnolia|mossy, message text, or PC file path to send to Phone Companion).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"device_act\",\"description\":\"Perform a safe gated OS or paired-device action (target=local:click|local:double_click|local:right_click|local:move|local:drag|local:type|local:key|local:scroll|local:invoke|local:uia_scroll|local:clipboard_set|local:clipboard_get|local:batch|<device_id>:<action>, content=x,y,text, x1,y1,x2,y2 for drag, or pipe-separated sequence for local:batch e.g. 'focus:Brave | wait:100 | key:Ctrl+t | wait:80 | type:youtube.com | key:Enter'). Prefer local:batch for multi-step UI sequences instead of 1 micro-action per turn. Respects dry-run preview, Double-Esc kill switch, and human input priority.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"skill_author\",\"description\":\"Skill Book: author and sandbox-verify a new reusable Python/sh skill (target=name or name:sh, content=script supporting --self-test).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"skill_run\",\"description\":\"Run a sandbox-verified skill (target=name for sandbox, or target=name@host to promote & run natively on the host OS device, content=optional arg).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"harness_diagnose\",\"description\":\"Inspect recent before/after change journal, verified skills, and live action status to diagnose root causes of any failure.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"skill_list\",\"description\":\"List the Skill Book protocol rules and all verified dynamic skills.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"host_files\",\"description\":\"Search user folders (Downloads, Desktop, Documents, Pictures, Videos, Music) recursively or any custom path/drive (e.g. C:\\\\Workstation) for files/images (target=path or filename query, content=optional 'attach').\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"host_control\",\"description\":\"Control host OS windows, media, volume, or brightness (target=minimize_window|maximize_window|close_window|swap_window|list_windows|focus_window|volume_set|volume_up|volume_down|volume_mute|media_next|media_prev|media_play_pause|brightness_set|brightness_up|brightness_down, content=window title or 0-100).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}},"
            "{\"name\":\"screen_observe\",\"description\":\"Capture the live host screen (target=full or window:<title>) so you can visually see what is on screen and verify actions.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"ui_tree\",\"description\":\"Inspect the live UI accessibility/window tree of the foreground or target window (target=foreground|uia|<window_title>), returning JSON elements {role,name,x,y,w,h} for precise clicking and verification.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"subagent_spawn\",\"description\":\"Spawn a background C11 harness subagent (target=role name, content=task prompt). Returns subagent id immediately.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\",\"content\"]}},"
            "{\"name\":\"subagent_status\",\"description\":\"Check status and result of a spawned subagent (target=subagent id like sa_1).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"subagent_list\",\"description\":\"List all spawned C11 harness subagents and their statuses.\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}},"
            "{\"name\":\"subagent_wait\",\"description\":\"Wait for one or all active background subagents to finish or block and return their verified results/questions (target=subagent_id or 'all', content=optional timeout_ms).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"ask_user\",\"description\":\"Pause and ask the user a clear clarifying question when blocked, an OS/app handler is not configured, or multiple approaches exist (target=question, content=optional comma-separated options).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"sensa_media\",\"description\":\"Inspect audio/video/image media file or URL using Sensa media kernels.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}},\"required\":[\"target\"]}},"
            "{\"name\":\"device_sense\",\"description\":\"Use local PC or connected device camera as external eyes, speakers as mouth, or mic as ears (target=eyes:local|eyes:phone|eyes:phone_live|eyes:phone_stop|mouth:local|mouth:phone|ears:local|ears:phone|list, content=text to speak for mouth:*).\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"target\"]}}"
            "]");
    }

    o += (size_t)snprintf(out_buf + o, out_cap - o, "}");
    free(esc);
    return (int)o;
}
#endif

static int ant_vt_chat(
    LilaInference *inf,
    LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    LilaInferResult *out_res
) {
    AnthropicImpl *im = (AnthropicImpl *)inf->impl;
    if (!im || !user_text || !out_res || !out_res->text || out_res->text_cap < 32) return -1;
    out_res->text[0] = '\0';

#ifdef _WIN32
    (void)ctx; (void)params; (void)cancel_flag; (void)on_token; (void)user_ctx;
    snprintf(out_res->error, sizeof(out_res->error), "anthropic_posix_only");
    return -1;
#else
    uint64_t t0 = lila_hal_now_ms();
    char *body = (char *)malloc(2097152);
    char *hdr  = (char *)malloc(4096);
    if (!body || !hdr) { free(body); free(hdr); return -1; }

    int blen = build_ant_request_body(im, ctx, user_text, params, body, 2097152);
    if (blen <= 0) { free(body); free(hdr); return -1; }

    char key_hdr[320] = {0};
    if (im->api_key[0]) {
        snprintf(key_hdr, sizeof(key_hdr), "x-api-key: %s\r\n", im->api_key);
    }
    int hlen = snprintf(hdr, 4096,
        "POST %s HTTP/1.1\r\n"
        "Host: %s:%u\r\n"
        "%s"
        "anthropic-version: %s\r\n"
        "Content-Type: application/json\r\n"
        "Accept: text/event-stream\r\n"
        "Content-Length: %d\r\n"
        "Connection: close\r\n\r\n",
        im->path, im->host, (unsigned)im->port, key_hdr, im->anthropic_version, blen);

    OaiConn conn;
    if (http_conn_open(&conn, im->use_tls, im->host, im->port, im->timeout_sec, out_res->error, sizeof(out_res->error)) != 0) {
        free(body); free(hdr);
        return -1;
    }
    if (oai_conn_write(&conn, hdr, hlen) < 0 || oai_conn_write(&conn, body, blen) < 0) {
        snprintf(out_res->error, sizeof(out_res->error), "http_write_failed");
        oai_conn_close(&conn);
        free(body); free(hdr);
        return -1;
    }
    free(body);
    free(hdr);

    AntSseState *st = (AntSseState *)calloc(1, sizeof(AntSseState));
    HttpStreamDecoder *dec = (HttpStreamDecoder *)calloc(1, sizeof(HttpStreamDecoder));
    char *line = (char *)malloc(65536);
    if (!st || !dec || !line) {
        free(st); free(dec); free(line);
        oai_conn_close(&conn);
        return -1;
    }
    st->res = out_res;
    st->on_token = on_token;
    st->user_ctx = user_ctx;
    st->on_thought = params ? params->on_thought : NULL;
    st->thought_ctx = params ? params->thought_ctx : NULL;
    if (params && params->on_stream_action) {
        st->action_acc.cb = params->on_stream_action;
        st->action_acc.ctx = params->stream_action_ctx;
    }
    st->cur_tool_idx = -1;
    dec->line = line;
    dec->line_cap = 65536;

    char chunk[2048];
    while (!(cancel_flag && *cancel_flag)) {
        int n = oai_conn_read(&conn, chunk, sizeof(chunk));
        if (n <= 0) break;
        http_dec_feed(dec, chunk, n, on_ant_line, st);
    }
    stream_action_flush(&st->action_acc);
    int http_status = dec->http_status;
    uint64_t t_first_tok = st->t_first_tok;
    free(line);
    free(dec);
    oai_conn_close(&conn);

    if (cancel_flag && *cancel_flag) {
        out_res->cancelled = 1;
        snprintf(out_res->finish_reason, sizeof(out_res->finish_reason), "cancelled");
    }
    if (http_status >= 400 || http_status == 0) {
        snprintf(out_res->error, sizeof(out_res->error), "http_status_%d", http_status);
        free(st);
        return -1;
    }

    for (int i = 0; i < LILA_INFER_MAX_TOOL_CALLS; ++i) {
        if (!st->tacc[i].name[0]) continue;
        LilaInferToolCall *tc = &out_res->tool_calls[out_res->tool_call_count];
        snprintf(tc->tool, sizeof(tc->tool), "%s", st->tacc[i].name);
        if (st->tacc[i].id[0]) {
            snprintf(tc->call_id, sizeof(tc->call_id), "%s", st->tacc[i].id);
        } else if (params && params->request_id) {
            snprintf(tc->call_id, sizeof(tc->call_id), "native-%016llx-%02d",
                     (unsigned long long)params->request_id, out_res->tool_call_count);
        }
        if (!inf_json_get_string(st->tacc[i].args, "target", tc->target, sizeof(tc->target))) {
            if (!inf_json_get_string(st->tacc[i].args, "path", tc->target, sizeof(tc->target))) {
                (void)inf_json_get_string(st->tacc[i].args, "file", tc->target, sizeof(tc->target));
            }
        }
        if (!inf_json_get_string(st->tacc[i].args, "content", tc->content, sizeof(tc->content))) {
            (void)inf_json_get_string(st->tacc[i].args, "code", tc->content, sizeof(tc->content));
        }
        out_res->tool_call_count++;
    }
    free(st);
    if (out_res->tool_call_count == 0) {
        extract_xml_tool_calls(out_res->text, out_res, params ? params->request_id : 0u);
    }

    uint64_t t_end = lila_hal_now_ms();
    out_res->prefill_ms = (double)((t_first_tok > t0) ? (t_first_tok - t0) : (t_end - t0));
    out_res->decode_ms  = (double)((t_first_tok > 0 && t_end > t_first_tok) ? (t_end - t_first_tok) : 1);
    out_res->tok_per_sec = (out_res->gen_tokens > 0) ? ((double)out_res->gen_tokens * 1000.0 / out_res->decode_ms) : 0.0;

    if (ctx) {
        lila_context_push(ctx, 1, user_text);
        if (out_res->text[0]) lila_context_push(ctx, 0, out_res->text);
    }
    return 0;
#endif
}

static void ant_vt_destroy(LilaInference *inf) {
    if (!inf) return;
    free(inf->impl);
    free(inf);
}

static const LilaInferVTable k_ant_vt = {
    ant_vt_is_ready,
    ant_vt_get_info,
    ant_vt_set_transient,
    ant_vt_chat,
    ant_vt_destroy
};

LilaInference *lila_infer_open_anthropic(const LilaAnthropicConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg || !cfg->model || !cfg->model[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "model is required");
        return NULL;
    }
    const char *burl = (cfg->base_url && cfg->base_url[0]) ? cfg->base_url : "https://api.anthropic.com/v1";
    AnthropicImpl *im = (AnthropicImpl *)calloc(1, sizeof(AnthropicImpl));
    LilaInference *inf = (LilaInference *)calloc(1, sizeof(LilaInference));
    if (!im || !inf) { free(im); free(inf); return NULL; }

    if (parse_endpoint_url(burl, "/messages", &im->use_tls, im->host, sizeof(im->host), &im->port, im->path, sizeof(im->path)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid base_url (expected http:// or https://)");
        free(im); free(inf);
        return NULL;
    }
    snprintf(im->base_url, sizeof(im->base_url), "%.255s", burl);
    snprintf(im->model, sizeof(im->model), "%.127s", cfg->model);
    if (cfg->api_key && cfg->api_key[0]) snprintf(im->api_key, sizeof(im->api_key), "%.255s", cfg->api_key);
    snprintf(im->anthropic_version, sizeof(im->anthropic_version), "%.31s",
             (cfg->anthropic_version && cfg->anthropic_version[0]) ? cfg->anthropic_version : "2023-06-01");
    im->timeout_sec = (cfg->timeout_sec > 0) ? cfg->timeout_sec : 120;
    im->is_local = (strcmp(im->host, "127.0.0.1") == 0 || strcmp(im->host, "localhost") == 0 || strcmp(im->host, "::1") == 0);

    inf->vt = &k_ant_vt;
    inf->impl = im;
    return inf;
}

/* ------------------------------------------------------------------------- */
/* 4. Public Dispatch Wrappers                                               */
/* ------------------------------------------------------------------------- */

int lila_infer_is_ready(const LilaInference *inf) {
    return (inf && inf->vt && inf->vt->is_ready) ? inf->vt->is_ready(inf) : 0;
}

void lila_infer_get_info(const LilaInference *inf, LilaInferInfo *out) {
    if (!out) return;
    if (inf && inf->vt && inf->vt->get_info) { inf->vt->get_info(inf, out); return; }
    memset(out, 0, sizeof(*out));
    snprintf(out->provider, sizeof(out->provider), "none");
}

void lila_infer_set_transient_context(LilaInference *inf, const char *ctx_text) {
    if (inf && inf->vt && inf->vt->set_transient_context) inf->vt->set_transient_context(inf, ctx_text);
}

int lila_infer_chat(
    LilaInference *inf,
    LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    LilaInferResult *out_res
) {
    if (!inf || !inf->vt || !inf->vt->chat) return -1;
    return inf->vt->chat(inf, ctx, user_text, params, cancel_flag, on_token, user_ctx, out_res);
}

void lila_infer_close(LilaInference *inf) {
    if (inf && inf->vt && inf->vt->destroy) inf->vt->destroy(inf);
}

int lila_infer_fast_decide(LilaInference *inf, const char *question, char *out_verdict, size_t cap) {
    if (!inf || !question || !question[0] || !out_verdict || cap < 2) return -1;
    out_verdict[0] = '\0';

    char buf[256];
    memset(buf, 0, sizeof(buf));

    LilaInferParams p;
    memset(&p, 0, sizeof(p));
    p.max_new_tokens = 24u;
    p.temperature    = 0.1f;
    p.enable_tools   = 0;

    LilaInferResult res;
    memset(&res, 0, sizeof(res));
    res.text     = buf;
    res.text_cap = sizeof(buf);

    LilaContextWindow tmp_ctx;
    lila_context_init(&tmp_ctx);

    int rc = lila_infer_chat(inf, &tmp_ctx, question, &p, NULL, NULL, NULL, &res);
    if (rc == 0) {
        snprintf(out_verdict, cap, "%s", buf);
    }
    return rc;
}
