/*
 * lila_relay.c — Standalone Pure-C11 LilaHub Far-Away Internet Relay Server
 *
 * Allows phones, microcontrollers (ESP32 / Pico W), smart devices, and Edge SBCs
 * to stay reachable when far away from your local LAN (with zero third-party
 * dependencies). Run on any VPS/server (`./lila-relay --port 8770 --token ...`).
 *
 * Protocol:
 *   GET  /health                -> unauthenticated health check
 *   POST /relay/register        -> register remote device (Bearer token + JSON)
 *   POST /relay/push/<node_id>  -> coordinator pushes command, waits up to 8s for reply
 *   POST /relay/cmd/<node_id>   -> alias for /relay/push/<node_id>
 *   GET  /relay/poll/<node_id>  -> device polls for pending command
 *   POST /relay/reply/<node_id> -> device posts command execution result
 *   GET  /relay/status          -> list online relayed devices
 */

#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define RELAY_MAX_DEVICES 64

typedef struct {
    int      active;
    char     node_id[64];
    char     device_type[24];
    char     capabilities[128];
    uint64_t last_seen_ms;
    int      has_pending_cmd;
    char     pending_cmd[2048];
    int      has_reply;
    char     reply_json[4096];
} RelaySlot;

static RelaySlot       g_slots[RELAY_MAX_DEVICES];
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cv = PTHREAD_COND_INITIALIZER;
static char            g_token[256] = "lila_relay_dev_token_0123456789abcdef";
static volatile int    g_stop = 0;

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

static void on_sig(int s) { (void)s; g_stop = 1; }

static int json_str(const char *json, const char *key, char *out, size_t cap) {
    if (!json || !key || !out || cap == 0) return 0;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[o++] = *p++;
    }
    out[o] = '\0';
    return 1;
}

static RelaySlot *find_or_alloc_slot(const char *node_id) {
    for (int i = 0; i < RELAY_MAX_DEVICES; ++i) {
        if (g_slots[i].active && strcmp(g_slots[i].node_id, node_id) == 0) return &g_slots[i];
    }
    for (int i = 0; i < RELAY_MAX_DEVICES; ++i) {
        if (!g_slots[i].active) {
            memset(&g_slots[i], 0, sizeof(g_slots[i]));
            g_slots[i].active = 1;
            snprintf(g_slots[i].node_id, sizeof(g_slots[i].node_id), "%s", node_id);
            return &g_slots[i];
        }
    }
    return NULL;
}

static int check_auth(const char *req) {
    const char *a = strstr(req, "Authorization: Bearer ");
    if (!a) a = strstr(req, "authorization: Bearer ");
    if (!a) return 0;
    a += 22;
    size_t tl = strlen(g_token);
    if (strncmp(a, g_token, tl) != 0) return 0;
    return (a[tl] == '\r' || a[tl] == '\n' || a[tl] == ' ');
}

static void send_json(int fd, int code, const char *reason, const char *body) {
    char hdr[512];
    size_t blen = strlen(body);
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n", code, reason, blen);
    (void)send(fd, hdr, (size_t)hlen, 0);
    (void)send(fd, body, blen, 0);
}

static void *handle_conn(void *arg) {
    int fd = *(int *)arg;
    free(arg);
    char req[8192] = {0};
    ssize_t n = recv(fd, req, sizeof(req) - 1, 0);
    if (n <= 0) { close(fd); return NULL; }

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);
    const char *body = strstr(req, "\r\n\r\n");
    body = body ? (body + 4) : "";

    if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        int active_count = 0;
        pthread_mutex_lock(&g_mu);
        for (int i = 0; i < RELAY_MAX_DEVICES; ++i) {
            if (g_slots[i].active) active_count++;
        }
        pthread_mutex_unlock(&g_mu);
        char out[256];
        snprintf(out, sizeof(out),
            "{\"ok\":true,\"status\":\"healthy\",\"service\":\"lila-relay\",\"devices\":%d}",
            active_count);
        send_json(fd, 200, "OK", out);
        close(fd);
        return NULL;
    }

    if (!check_auth(req)) {
        send_json(fd, 401, "Unauthorized", "{\"error\":\"unauthorized\"}");
        close(fd);
        return NULL;
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/relay/status") == 0) {
        char out[8192];
        pthread_mutex_lock(&g_mu);
        uint64_t now = now_ms();
        int count = 0;
        for (int i = 0; i < RELAY_MAX_DEVICES; ++i) {
            if (g_slots[i].active) count++;
        }
        size_t o = (size_t)snprintf(out, sizeof(out), "{\"ok\":true,\"count\":%d,\"devices\":[", count);
        int first = 1;
        for (int i = 0; i < RELAY_MAX_DEVICES && o + 200 < sizeof(out); ++i) {
            if (!g_slots[i].active) continue;
            int online = (now - g_slots[i].last_seen_ms) < 45000u ? 1 : 0;
            o += (size_t)snprintf(out + o, sizeof(out) - o,
                "%s{\"node_id\":\"%s\",\"device_type\":\"%s\",\"online\":%s,\"capabilities\":\"%s\"}",
                first ? "" : ",", g_slots[i].node_id, g_slots[i].device_type,
                online ? "true" : "false", g_slots[i].capabilities);
            first = 0;
        }
        snprintf(out + o, sizeof(out) - o, "]}");
        pthread_mutex_unlock(&g_mu);
        send_json(fd, 200, "OK", out);
        close(fd);
        return NULL;
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/relay/register") == 0) {
        char nid[64] = {0}, dtype[24] = "smart_device", caps[128] = "command";
        if (!json_str(body, "node_id", nid, sizeof(nid)) || !nid[0]) {
            send_json(fd, 400, "Bad Request", "{\"error\":\"missing_node_id\"}");
            close(fd);
            return NULL;
        }
        (void)json_str(body, "device_type", dtype, sizeof(dtype));
        (void)json_str(body, "capabilities", caps, sizeof(caps));
        pthread_mutex_lock(&g_mu);
        RelaySlot *s = find_or_alloc_slot(nid);
        if (s) {
            snprintf(s->device_type, sizeof(s->device_type), "%s", dtype);
            snprintf(s->capabilities, sizeof(s->capabilities), "%s", caps);
            s->last_seen_ms = now_ms();
        }
        pthread_mutex_unlock(&g_mu);
        send_json(fd, s ? 200 : 503, s ? "OK" : "Full", s ? "{\"registered\":true}" : "{\"error\":\"relay_full\"}");
        close(fd);
        return NULL;
    }

    if (strcmp(method, "GET") == 0 && strncmp(path, "/relay/poll/", 12) == 0) {
        const char *nid = path + 12;
        char cmd[2048] = {0};
        int has = 0;
        pthread_mutex_lock(&g_mu);
        RelaySlot *s = find_or_alloc_slot(nid);
        if (s) {
            s->last_seen_ms = now_ms();
            if (s->has_pending_cmd) {
                snprintf(cmd, sizeof(cmd), "%s", s->pending_cmd);
                s->has_pending_cmd = 0;
                has = 1;
            }
        }
        pthread_mutex_unlock(&g_mu);
        send_json(fd, 200, "OK", has ? cmd : "{\"pending\":false}");
        close(fd);
        return NULL;
    }

    if (strcmp(method, "POST") == 0 && strncmp(path, "/relay/reply/", 13) == 0) {
        const char *nid = path + 13;
        pthread_mutex_lock(&g_mu);
        RelaySlot *s = find_or_alloc_slot(nid);
        if (s) {
            s->last_seen_ms = now_ms();
            snprintf(s->reply_json, sizeof(s->reply_json), "%s", body[0] ? body : "{\"ok\":true}");
            s->has_reply = 1;
            pthread_cond_broadcast(&g_cv);
        }
        pthread_mutex_unlock(&g_mu);
        send_json(fd, 200, "OK", "{\"accepted\":true}");
        close(fd);
        return NULL;
    }

    if (strcmp(method, "POST") == 0 &&
        (strncmp(path, "/relay/push/", 12) == 0 ||
         strncmp(path, "/relay/cmd/", 11) == 0 ||
         strcmp(path, "/cmd") == 0)) {
        char nid[64] = {0};
        if (strncmp(path, "/relay/push/", 12) == 0)     snprintf(nid, sizeof(nid), "%.63s", path + 12);
        else if (strncmp(path, "/relay/cmd/", 11) == 0) snprintf(nid, sizeof(nid), "%.63s", path + 11);
        else (void)json_str(body, "node_id", nid, sizeof(nid));
        if (!nid[0]) { send_json(fd, 400, "Bad Request", "{\"error\":\"missing_node_id\"}"); close(fd); return NULL; }

        char reply[4096] = {0};
        int got = 0;
        pthread_mutex_lock(&g_mu);
        RelaySlot *s = find_or_alloc_slot(nid);
        if (s) {
            snprintf(s->pending_cmd, sizeof(s->pending_cmd), "%s", body);
            s->has_pending_cmd = 1;
            s->has_reply = 0;
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_sec += 8;
            while (!s->has_reply && !g_stop) {
                if (pthread_cond_timedwait(&g_cv, &g_mu, &ts) != 0) break;
            }
            if (s->has_reply) {
                snprintf(reply, sizeof(reply), "%s", s->reply_json);
                s->has_reply = 0;
                got = 1;
            }
        }
        pthread_mutex_unlock(&g_mu);
        if (got) send_json(fd, 200, "OK", reply);
        else send_json(fd, 202, "Accepted", "{\"queued\":true,\"status\":\"dispatched_to_relay\"}");
        close(fd);
        return NULL;
    }

    send_json(fd, 404, "Not Found", "{\"error\":\"not_found\"}");
    close(fd);
    return NULL;
}

int main(int argc, char **argv) {
    uint16_t port = 8770;
    const char *env_tok = getenv("LILA_RELAY_TOKEN");
    if (env_tok && env_tok[0]) snprintf(g_token, sizeof(g_token), "%s", env_tok);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = (uint16_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) snprintf(g_token, sizeof(g_token), "%s", argv[++i]);
    }
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        perror("lila-relay bind/listen");
        return 1;
    }
    printf("[lila-relay] Pure-C11 Remote Relay listening on 0.0.0.0:%u\n", (unsigned)port);
    fflush(stdout);
    while (!g_stop) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) break;
        int *pfd = (int *)malloc(sizeof(int));
        if (pfd) {
            *pfd = cli;
            pthread_t th;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&th, &attr, handle_conn, pfd) != 0) { free(pfd); close(cli); }
            pthread_attr_destroy(&attr);
        } else close(cli);
    }
    close(srv);
    return 0;
}
