/*
 * lila_cli.c — Standalone Pure C11 Terminal CLI for Lila (replaces `lila.py`)
 *
 * Usage:
 *   ./lila-cli                       # Interactive terminal chat on ASI v2.6
 *   ./lila-cli -p "Hello Lila"       # One-shot prompt
 *   ./lila-cli --status              # Show C11 Hub, Sandbox, and Sentinel host status
 *   ./lila-cli --mcp                 # MCP stdio JSON-RPC bridge to local daemon
 */

#include "lila_asi_bridge.h"
#include "lila_mcp.h"
#include "lila_personality.h"
#include "../lila_hub/lila_hub.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_system/lila_system.h"
#include "../lila_hal.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

uint64_t lila_hal_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

int lila_hal_random_bytes(uint8_t *out, size_t len) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(out, 1, len, f);
    fclose(f);
    return (got == len) ? 0 : -1;
}

static void on_tok(const char *piece, size_t len, void *ctx) {
    (void)ctx;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
}

static void extract_json_id_token(const char *json, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    snprintf(out, out_cap, "null");
    if (!json) return;

    const char *p = strstr(json, "\"id\"");
    if (!p) return;
    p += 4;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != ':') return;
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;

    if (*p == '"') {
        size_t i = 0;
        out[i++] = *p++;
        while (*p && i + 2 < out_cap) {
            if (*p == '\\' && p[1]) {
                out[i++] = *p++;
                out[i++] = *p++;
            } else if (*p == '"') {
                out[i++] = *p++;
                out[i] = '\0';
                return;
            } else {
                out[i++] = *p++;
            }
        }
        snprintf(out, out_cap, "null");
        return;
    }

    size_t i = 0;
    while (*p && (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E') && i + 1 < out_cap) {
        out[i++] = *p++;
    }
    if (i > 0) out[i] = '\0';
}

static int http_post_mcp(
    uint16_t port,
    const char *token,
    const char *body,
    size_t body_len,
    char *resp_body,
    size_t resp_cap
) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }

    char header[1024];
    int hlen = snprintf(header, sizeof(header),
        "POST /mcp HTTP/1.1\r\n"
        "Host: 127.0.0.1:%u\r\n"
        "Content-Type: application/json\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n",
        (unsigned)port, token, body_len);
    if (hlen <= 0 || (size_t)hlen >= sizeof(header)) {
        close(fd);
        return -1;
    }

    size_t sent = 0;
    while (sent < (size_t)hlen) {
        ssize_t w = send(fd, header + sent, (size_t)hlen - sent, 0);
        if (w <= 0) { close(fd); return -1; }
        sent += (size_t)w;
    }
    sent = 0;
    while (sent < body_len) {
        ssize_t w = send(fd, body + sent, body_len - sent, 0);
        if (w <= 0) { close(fd); return -1; }
        sent += (size_t)w;
    }

    char *raw = (char *)malloc(65536);
    if (!raw) { close(fd); return -1; }
    size_t total = 0;
    while (total + 1 < 65536) {
        ssize_t r = recv(fd, raw + total, 65535 - total, 0);
        if (r <= 0) break;
        total += (size_t)r;
    }
    raw[total] = '\0';
    close(fd);

    int status = 0;
    if (strncmp(raw, "HTTP/1.", 7) == 0) {
        const char *sp = strchr(raw, ' ');
        if (sp) status = atoi(sp + 1);
    }

    const char *sep = strstr(raw, "\r\n\r\n");
    if (!sep || status < 200 || status >= 300) {
        free(raw);
        return -2;
    }

    const char *b = sep + 4;
    size_t blen = strlen(b);
    if (blen >= resp_cap) blen = resp_cap - 1;
    memcpy(resp_body, b, blen);
    resp_body[blen] = '\0';
    while (blen > 0 && (resp_body[blen - 1] == '\n' || resp_body[blen - 1] == '\r')) {
        resp_body[--blen] = '\0';
    }
    free(raw);
    return 0;
}

static int run_mcp_stdio(uint16_t port, const char *token) {
    char *line = (char *)malloc(65536);
    char *resp = (char *)malloc(65536);
    if (!line || !resp) {
        free(line);
        free(resp);
        return 1;
    }

    while (fgets(line, 65536, stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        const char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) continue;

        int rc = http_post_mcp(port, token, p, strlen(p), resp, 65536);
        if (rc == 0) {
            if (resp[0]) {
                printf("%s\n", resp);
                fflush(stdout);
            }
        } else {
            char id_tok[128];
            extract_json_id_token(p, id_tok, sizeof(id_tok));
            const char *msg = (rc == -1)
                ? "Lila daemon unreachable"
                : "Lila daemon returned HTTP error";
            printf("{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":-32000,\"message\":\"%s\"}}\n",
                   id_tok, msg);
            fflush(stdout);
        }
    }

    free(line);
    free(resp);
    return 0;
}

int main(int argc, char **argv) {
    const char *prompt = NULL;
    int status_only = 0;
    int mcp_mode = 0;
    uint16_t port = 8765;
    const char *port_env = getenv("LILA_PORT");
    if (port_env && port_env[0]) {
        int pv = atoi(port_env);
        if (pv > 0 && pv <= 65535) port = (uint16_t)pv;
    }

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--status") == 0) status_only = 1;
        else if (strcmp(argv[i], "--mcp") == 0) mcp_mode = 1;
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            int pv = atoi(argv[++i]);
            if (pv > 0 && pv <= 65535) port = (uint16_t)pv;
        }
        else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("lila-cli (Pure C11)\n"
                   "  --status             Print C11 Hub, Sandbox & Sentinel status\n"
                   "  --mcp                Run MCP JSON-RPC 2.0 stdio bridge to daemon\n"
                   "  --port <N>           Daemon port for --mcp (default 8765)\n"
                   "  -p \"<text>\"          Run one-shot prompt on ASI v2.6\n"
                   "  (no args)            Interactive terminal chat\n");
            return 0;
        }
    }

    if (mcp_mode) {
        const char *token = getenv("LILA_API_TOKEN");
        if (!token || strlen(token) < 32) {
            token = "lila_c11_local_dev_token_0123456789abcdef";
        }
        return run_mcp_stdio(port, token);
    }

    if (status_only) {
        LilaHostIsolation iso;
        lila_sandbox_assess_host(&iso);
        LilaSentinelSnapshot snap;
        lila_sentinel_collect("/", &snap);
        char sb[512], sn[512];
        lila_sandbox_status_json(&iso, sb, sizeof(sb));
        lila_sentinel_json(&snap, sn, sizeof(sn));
        printf("Sandbox : %s\nSentinel: %s\n", sb, sn);
        return 0;
    }

    /* Model-agnostic: LILA_ASI_LIB / LILA_ASI_PATH / LILA_MODEL_DIR or the
       bridge's standard search paths; no model name is hardcoded here. */
    const char *lib_path   = getenv("LILA_ASI_LIB");
    const char *model_path = getenv("LILA_ASI_PATH");
    if (!lib_path || !lib_path[0]) lib_path = NULL;
    if (!model_path || !model_path[0]) model_path = NULL;

    LilaAsiBridgeConfig acfg = { lib_path, model_path, 2048u, 2u };
    char err[256] = {0};
    LilaAsiBridge *asi = lila_asi_bridge_open(&acfg, err, sizeof(err));
    if (!asi) {
        fprintf(stderr, "Failed to open ASI model: %s\n", err);
        return 1;
    }

    char reply[8192];
    LilaAsiGenStats st;
    if (prompt) {
        lila_asi_bridge_chat(asi, prompt, 256u, 0.55f, NULL, on_tok, NULL, reply, sizeof(reply), &st);
        printf("\n[%.1f tok/s | %u tokens]\n", st.tok_per_sec, st.gen_tokens);
        lila_asi_bridge_close(asi);
        return 0;
    }

    printf("Lila C11 CLI (%s) — type 'exit' to quit.\n", lila_asi_bridge_model_name(asi));
    char line[2048];
    for (;;) {
        printf("\nYou: ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;
        if (strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0) break;
        printf("Lila: ");
        fflush(stdout);
        lila_asi_bridge_chat(asi, line, 256u, 0.55f, NULL, on_tok, NULL, reply, sizeof(reply), &st);
        printf("\n");
    }

    lila_asi_bridge_close(asi);
    return 0;
}
