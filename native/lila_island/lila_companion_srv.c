#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <wincrypt.h>

#include "lila_companion_srv.h"
#include "../lila_companion_web.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct {
    LilaCompanionDaemonFn daemon_fn;
    SOCKET                listen_sock;
    HANDLE                thread;
    CRITICAL_SECTION      lock;
    int                   lock_init;
    volatile LONG         running;
    unsigned short        port;
    char                  lan_ip[64];
    char                  ips[8][64];
    int                   ip_count;
    int                   ip_idx;
    char                  token[24];
} g_srv;

static void gen_pair_token(char out[24]) {
    unsigned char raw[6] = {0};
    HCRYPTPROV prov = 0;
    if (CryptAcquireContextW(&prov, NULL, NULL, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) {
        CryptGenRandom(prov, sizeof(raw), raw);
        CryptReleaseContext(prov, 0);
    } else {
        ULONGLONG t = GetTickCount64() ^ ((ULONGLONG)GetCurrentProcessId() << 16);
        for (int i = 0; i < 6; ++i) {
            t = t * 6364136223846793005ULL + 1ULL;
            raw[i] = (unsigned char)((t >> 32) & 0xFFu);
        }
    }
    snprintf(out, 24, "%02x%02x%02x%02x%02x%02x",
             raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]);
}

static void get_pair_token_path(char out[MAX_PATH]) {
    const char *la = getenv("LOCALAPPDATA");
    if (la && la[0]) {
        snprintf(out, MAX_PATH, "%s\\LilaDesktop\\NativeIsland\\pair_token.txt", la);
    } else {
        snprintf(out, MAX_PATH, "pair_token.txt");
    }
}

static int load_pair_token(char out[24]) {
    char path[MAX_PATH];
    get_pair_token_path(path);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char buf[32] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == '\n' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    if (n != 12) return -1;
    for (size_t i = 0; i < 12; ++i) {
        if (!isxdigit((unsigned char)buf[i])) return -1;
    }
    snprintf(out, 24, "%s", buf);
    return 0;
}

static void save_pair_token(const char *tok) {
    if (!tok || !tok[0]) return;
    char path[MAX_PATH];
    get_pair_token_path(path);
    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "%s\n", tok);
        fclose(f);
    }
}

static int is_usable_ipv4(const char *ip) {
    if (!ip || !ip[0]) return 0;
    if (strncmp(ip, "127.", 4) == 0) return 0;
    if (strncmp(ip, "169.254.", 8) == 0) return 0;
    if (strcmp(ip, "0.0.0.0") == 0) return 0;
    return 1;
}

static void add_unique_ip(char list[8][64], int *cnt, const char *ip) {
    if (!is_usable_ipv4(ip) || *cnt >= 8) return;
    for (int i = 0; i < *cnt; ++i) {
        if (strcmp(list[i], ip) == 0) return;
    }
    snprintf(list[*cnt], 64, "%s", ip);
    (*cnt)++;
}

static void detect_lan_ips(void) {
    char raw[8][64];
    int raw_cnt = 0;
    char probe_ip[64] = {0};

    const char *probes[2] = { "192.168.1.1", "8.8.8.8" };
    for (int p = 0; p < 2; ++p) {
        SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (s == INVALID_SOCKET) continue;
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(53);
        inet_pton(AF_INET, probes[p], &dst.sin_addr);
        if (connect(s, (struct sockaddr *)&dst, sizeof(dst)) == 0) {
            struct sockaddr_in loc;
            int loc_len = (int)sizeof(loc);
            if (getsockname(s, (struct sockaddr *)&loc, &loc_len) == 0) {
                char buf[64] = {0};
                if (inet_ntop(AF_INET, &loc.sin_addr, buf, sizeof(buf)) && is_usable_ipv4(buf)) {
                    if (!probe_ip[0]) snprintf(probe_ip, sizeof(probe_ip), "%s", buf);
                    add_unique_ip(raw, &raw_cnt, buf);
                }
            }
        }
        closesocket(s);
    }

    char host[128] = {0};
    if (gethostname(host, sizeof(host) - 1) == 0) {
        struct addrinfo hints, *res = NULL;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family = AF_INET;
        if (getaddrinfo(host, NULL, &hints, &res) == 0 && res) {
            for (struct addrinfo *it = res; it; it = it->ai_next) {
                struct sockaddr_in *sin = (struct sockaddr_in *)it->ai_addr;
                char buf[64] = {0};
                if (inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
                    add_unique_ip(raw, &raw_cnt, buf);
                }
            }
            freeaddrinfo(res);
        }
    }

    /* Order: 1) Windows Mobile Hotspot (192.168.137.1), 2) default-route LAN/Wi-Fi, 3) others */
    int out_cnt = 0;
    for (int i = 0; i < raw_cnt; ++i) {
        if (strcmp(raw[i], "192.168.137.1") == 0) {
            add_unique_ip(g_srv.ips, &out_cnt, raw[i]);
        }
    }
    if (probe_ip[0]) {
        add_unique_ip(g_srv.ips, &out_cnt, probe_ip);
    }
    for (int i = 0; i < raw_cnt; ++i) {
        add_unique_ip(g_srv.ips, &out_cnt, raw[i]);
    }
    if (out_cnt == 0) {
        snprintf(g_srv.ips[0], 64, "127.0.0.1");
        out_cnt = 1;
    }
    g_srv.ip_count = out_cnt;
    if (g_srv.ip_idx < 0 || g_srv.ip_idx >= g_srv.ip_count) g_srv.ip_idx = 0;
    snprintf(g_srv.lan_ip, sizeof(g_srv.lan_ip), "%s", g_srv.ips[g_srv.ip_idx]);
}

static void send_http_ex(SOCKET c, int code, const char *status,
                         const char *ctype, const char *extra_hdr,
                         const char *body, size_t body_len) {
    char hdr[768];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Cache-Control: no-store\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        code, status, ctype, body_len, extra_hdr ? extra_hdr : ""
    );
    if (hlen > 0) send(c, hdr, hlen, 0);
    if (body && body_len > 0) {
        size_t sent = 0;
        while (sent < body_len) {
            int n = send(c, body + sent, (int)(body_len - sent), 0);
            if (n <= 0) break;
            sent += (size_t)n;
        }
    }
}

static void send_http(SOCKET c, int code, const char *status,
                      const char *ctype, const char *body, size_t body_len) {
    send_http_ex(c, code, status, ctype, NULL, body, body_len);
}

static int ci_header_value(const char *req, const char *name, char *out, size_t cap) {
    size_t nlen = strlen(name);
    const char *p = req;
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        if ((size_t)(eol - p) > nlen + 1) {
            int match = 1;
            for (size_t i = 0; i < nlen; ++i) {
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) {
                    match = 0;
                    break;
                }
            }
            if (match && p[nlen] == ':') {
                const char *v = p + nlen + 1;
                while (v < eol && (*v == ' ' || *v == '\t')) ++v;
                size_t vlen = (size_t)(eol - v);
                if (vlen >= cap) vlen = cap - 1;
                memcpy(out, v, vlen);
                out[vlen] = '\0';
                return 1;
            }
        }
        p = eol + 2;
    }
    return 0;
}

static void extract_json_str(const char *json, const char *key, char *out, size_t cap, const char *defval) {
    snprintf(out, cap, "%s", defval ? defval : "");
    if (!json || !key) return;
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == ':')) ++p;
    if (*p != '"') return;
    ++p;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        if (*p == '\\' && p[1]) ++p;
        out[i++] = *p++;
    }
    out[i] = '\0';
}

static void handle_client(SOCKET c, const char *peer_ip) {
    DWORD tv = 5000;
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));

    char *buf = (char *)malloc(327680);
    if (!buf) { closesocket(c); return; }

    int total = 0;
    int hdr_end = -1;
    int content_len = 0;
    while (total < 327679) {
        int n = recv(c, buf + total, 327679 - total, 0);
        if (n <= 0) break;
        total += n;
        buf[total] = '\0';
        if (hdr_end < 0) {
            char *e = strstr(buf, "\r\n\r\n");
            if (e) {
                hdr_end = (int)(e - buf) + 4;
                char cl[32] = {0};
                if (ci_header_value(buf, "Content-Length", cl, sizeof(cl))) {
                    content_len = atoi(cl);
                    if (content_len < 0) content_len = 0;
                    if (content_len > 300000) content_len = 300000;
                }
            }
        }
        if (hdr_end >= 0 && total >= hdr_end + content_len) break;
    }

    if (total <= 0 || hdr_end < 0) {
        free(buf);
        closesocket(c);
        return;
    }

    char method[16] = {0}, target[256] = {0};
    if (sscanf(buf, "%15s %255s", method, target) != 2) {
        free(buf);
        closesocket(c);
        return;
    }

    char path[256] = {0}, query[128] = {0};
    char *q = strchr(target, '?');
    if (q) {
        size_t plen = (size_t)(q - target);
        if (plen >= sizeof(path)) plen = sizeof(path) - 1;
        memcpy(path, target, plen);
        path[plen] = '\0';
        snprintf(query, sizeof(query), "%s", q + 1);
    } else {
        snprintf(path, sizeof(path), "%s", target);
    }

    const char *body = buf + hdr_end;

    char cur_tok[24] = {0};
    EnterCriticalSection(&g_srv.lock);
    snprintf(cur_tok, sizeof(cur_tok), "%s", g_srv.token);
    LeaveCriticalSection(&g_srv.lock);

    char hdr_tok[64] = {0};
    (void)ci_header_value(buf, "X-Lila-Pair", hdr_tok, sizeof(hdr_tok));

    char qp_tok[64] = {0};
    const char *pt = strstr(query, "pair=");
    if (pt) {
        pt += 5;
        size_t i = 0;
        while (*pt && *pt != '&' && i + 1 < sizeof(qp_tok)) qp_tok[i++] = *pt++;
        qp_tok[i] = '\0';
    }

    char cookie_hdr[256] = {0}, cookie_tok[64] = {0};
    if (ci_header_value(buf, "Cookie", cookie_hdr, sizeof(cookie_hdr))) {
        const char *cp = strstr(cookie_hdr, "lila_pair=");
        if (cp) {
            cp += 10;
            size_t i = 0;
            while (*cp && *cp != ';' && *cp != ' ' && i + 1 < sizeof(cookie_tok)) {
                cookie_tok[i++] = *cp++;
            }
            cookie_tok[i] = '\0';
        }
    }

    int authed = (strcmp(hdr_tok, cur_tok) == 0) ||
                 (strcmp(qp_tok, cur_tok) == 0) ||
                 (strcmp(cookie_tok, cur_tok) == 0);

    if (strcmp(method, "GET") == 0 && strcmp(path, "/manifest.json") == 0) {
        send_http(c, 200, "OK", "application/manifest+json; charset=utf-8",
                  LILA_COMPANION_MANIFEST_JSON, sizeof(LILA_COMPANION_MANIFEST_JSON) - 1);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        if (!authed) {
            send_http(c, 401, "Unauthorized", "text/html; charset=utf-8",
                      LILA_COMPANION_UNAUTHORIZED_HTML, sizeof(LILA_COMPANION_UNAUTHORIZED_HTML) - 1);
        } else {
            char set_ck[160] = {0};
            if (strcmp(qp_tok, cur_tok) == 0) {
                snprintf(set_ck, sizeof(set_ck),
                         "Set-Cookie: lila_pair=%s; Path=/; Max-Age=2592000; SameSite=Lax\r\n",
                         cur_tok);
            }
            send_http_ex(c, 200, "OK", "text/html; charset=utf-8",
                         set_ck[0] ? set_ck : NULL,
                         LILA_COMPANION_HTML, sizeof(LILA_COMPANION_HTML) - 1);
        }
    } else if (strncmp(path, "/api/", 5) == 0) {
        if (!authed) {
            const char *err = "{\"error\":\"unauthorized_pair_token\"}";
            send_http(c, 401, "Unauthorized", "application/json", err, strlen(err));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/heartbeat") == 0) {
            const char *ok = "{\"ok\":true}";
            send_http(c, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/poll") == 0) {
            const char *ok = "{\"cmd\":\"none\"}";
            send_http(c, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/register") == 0) {
            char node_id[64], dtype[32], caps[128];
            extract_json_str(body, "node_id", node_id, sizeof(node_id), "phone-web");
            extract_json_str(body, "device_type", dtype, sizeof(dtype), "phone");
            extract_json_str(body, "capabilities", caps, sizeof(caps), "chat,voice,camera,eye,telemetry,vibrate,notify");
            char reg_body[512];
            snprintf(reg_body, sizeof(reg_body),
                     "{\"node_id\":\"%s\",\"device_type\":\"%s\","
                     "\"local_host\":\"%s\",\"local_port\":%u,"
                     "\"transport_mode\":\"local_offline\",\"capabilities\":\"%s\"}",
                     node_id, dtype, peer_ip, (unsigned)g_srv.port, caps);
            char *resp = (char *)calloc(1, 8192);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/hub/devices/register", reg_body, resp, 8192) == 0) {
                send_http(c, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *ok = "{\"registered\":true}";
                send_http(c, 200, "OK", "application/json", ok, strlen(ok));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/cancel") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn) {
                (void)g_srv.daemon_fn("POST", "/chat/cancel", "{}", resp, 1024);
            }
            free(resp);
            const char *ok = "{\"ok\":true,\"cancelled\":true}";
            send_http(c, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/eye_frame") == 0) {
            char *resp = (char *)calloc(1, 2048);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/screen/frame", body, resp, 2048) == 0 && resp[0]) {
                send_http(c, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *err = "{\"error\":\"daemon_unavailable\"}";
                send_http(c, 502, "Bad Gateway", "application/json", err, strlen(err));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
            char *resp = (char *)calloc(1, 32768);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/chat", body, resp, 32768) == 0 && resp[0]) {
                send_http(c, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *err = "{\"error\":\"daemon_unavailable\"}";
                send_http(c, 502, "Bad Gateway", "application/json", err, strlen(err));
            }
            free(resp);
        } else {
            const char *nf = "{\"error\":\"not_found\"}";
            send_http(c, 404, "Not Found", "application/json", nf, strlen(nf));
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/favicon.ico") == 0) {
        send_http(c, 204, "No Content", "image/x-icon", "", 0);
    } else {
        const char *nf = "{\"error\":\"not_found\"}";
        send_http(c, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    closesocket(c);
}

typedef struct {
    SOCKET c;
    char   peer_ip[64];
} CompanionClientArg;

static DWORD WINAPI client_worker_fn(LPVOID arg) {
    CompanionClientArg *ca = (CompanionClientArg *)arg;
    if (ca) {
        handle_client(ca->c, ca->peer_ip);
        free(ca);
    }
    return 0;
}

static DWORD WINAPI srv_thread_fn(LPVOID arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g_srv.running, 1, 1) == 1) {
        struct sockaddr_in peer;
        int plen = (int)sizeof(peer);
        SOCKET c = accept(g_srv.listen_sock, (struct sockaddr *)&peer, &plen);
        if (c == INVALID_SOCKET) {
            if (InterlockedCompareExchange(&g_srv.running, 1, 1) == 0) break;
            Sleep(50);
            continue;
        }
        CompanionClientArg *ca = (CompanionClientArg *)malloc(sizeof(CompanionClientArg));
        if (ca) {
            ca->c = c;
            snprintf(ca->peer_ip, sizeof(ca->peer_ip), "127.0.0.1");
            inet_ntop(AF_INET, &peer.sin_addr, ca->peer_ip, sizeof(ca->peer_ip));
            HANDLE th = CreateThread(NULL, 0, client_worker_fn, ca, 0, NULL);
            if (th) {
                CloseHandle(th);
            } else {
                handle_client(ca->c, ca->peer_ip);
                free(ca);
            }
        } else {
            char peer_ip[64] = "127.0.0.1";
            inet_ntop(AF_INET, &peer.sin_addr, peer_ip, sizeof(peer_ip));
            handle_client(c, peer_ip);
        }
    }
    return 0;
}

int lila_companion_srv_start(LilaCompanionDaemonFn daemon_fn) {
    WSADATA wsa;
    (void)WSAStartup(MAKEWORD(2, 2), &wsa);

    if (!g_srv.lock_init) {
        InitializeCriticalSection(&g_srv.lock);
        g_srv.lock_init = 1;
    }
    if (InterlockedCompareExchange(&g_srv.running, 1, 1) == 1) return 0;

    g_srv.daemon_fn = daemon_fn;
    EnterCriticalSection(&g_srv.lock);
    detect_lan_ips();
    if (!g_srv.token[0] && load_pair_token(g_srv.token) != 0) {
        gen_pair_token(g_srv.token);
        save_pair_token(g_srv.token);
    }
    LeaveCriticalSection(&g_srv.lock);

    SOCKET s = INVALID_SOCKET;
    unsigned short ports[2] = { 8768, 8769 };
    for (int i = 0; i < 2; ++i) {
        s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) continue;
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(ports[i]);
        if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(s, 16) == 0) {
            g_srv.port = ports[i];
            break;
        }
        closesocket(s);
        s = INVALID_SOCKET;
    }
    if (s == INVALID_SOCKET) return -1;

    g_srv.listen_sock = s;
    InterlockedExchange(&g_srv.running, 1);
    g_srv.thread = CreateThread(NULL, 0, srv_thread_fn, NULL, 0, NULL);
    if (!g_srv.thread) {
        InterlockedExchange(&g_srv.running, 0);
        closesocket(s);
        g_srv.listen_sock = INVALID_SOCKET;
        return -1;
    }
    return 0;
}

void lila_companion_srv_stop(void) {
    if (InterlockedExchange(&g_srv.running, 0) == 0) return;
    if (g_srv.listen_sock != INVALID_SOCKET) {
        closesocket(g_srv.listen_sock);
        g_srv.listen_sock = INVALID_SOCKET;
    }
    if (g_srv.thread) {
        WaitForSingleObject(g_srv.thread, 1500);
        CloseHandle(g_srv.thread);
        g_srv.thread = NULL;
    }
}

void lila_companion_get_url(char *out, size_t cap) {
    if (!out || cap == 0) return;
    EnterCriticalSection(&g_srv.lock);
    snprintf(out, cap, "http://%s:%u/?pair=%s",
             g_srv.lan_ip[0] ? g_srv.lan_ip : "127.0.0.1",
             (unsigned)(g_srv.port ? g_srv.port : 8768),
             g_srv.token);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_get_masked_url(char *out, size_t cap) {
    if (!out || cap == 0) return;
    EnterCriticalSection(&g_srv.lock);
    char tail[8] = {0};
    size_t tlen = strlen(g_srv.token);
    snprintf(tail, sizeof(tail), "%s", tlen >= 4 ? g_srv.token + tlen - 4 : g_srv.token);
    snprintf(out, cap, "http://%s:%u/?pair=****%s",
             g_srv.lan_ip[0] ? g_srv.lan_ip : "127.0.0.1",
             (unsigned)(g_srv.port ? g_srv.port : 8768),
             tail);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_rotate_token(void) {
    if (!g_srv.lock_init) return;
    EnterCriticalSection(&g_srv.lock);
    gen_pair_token(g_srv.token);
    save_pair_token(g_srv.token);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_cycle_ip(void) {
    if (!g_srv.lock_init) return;
    EnterCriticalSection(&g_srv.lock);
    int prev_idx = g_srv.ip_idx;
    char prev_ip[64];
    snprintf(prev_ip, sizeof(prev_ip), "%s", g_srv.lan_ip);
    detect_lan_ips();
    if (g_srv.ip_count > 1) {
        g_srv.ip_idx = (prev_idx + 1) % g_srv.ip_count;
        if (strcmp(g_srv.ips[g_srv.ip_idx], prev_ip) == 0) {
            g_srv.ip_idx = (g_srv.ip_idx + 1) % g_srv.ip_count;
        }
    } else {
        g_srv.ip_idx = 0;
    }
    snprintf(g_srv.lan_ip, sizeof(g_srv.lan_ip), "%s", g_srv.ips[g_srv.ip_idx]);
    LeaveCriticalSection(&g_srv.lock);
}

int lila_companion_ip_count(void) {
    if (!g_srv.lock_init) return 0;
    EnterCriticalSection(&g_srv.lock);
    int c = g_srv.ip_count;
    LeaveCriticalSection(&g_srv.lock);
    return c;
}
