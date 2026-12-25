/*
 * lila_mcp_client.c — Pure-C11 MCP client over HTTP, HTTPS (TLS) and stdio
 */
#include "lila_mcp_client.h"
#include "../lila_core/lila_tls.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static void esc_json(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && o + 7 < cap; ++p) {
        if (*p == '"' || *p == '\\') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (*p >= 0x20u) dst[o++] = (char)*p;
    }
    dst[o] = '\0';
}

const char *lila_mcp_client_scheme(const char *url) {
    if (!url) return NULL;
    if (strncmp(url, "http://", 7) == 0) return "http";
    if (strncmp(url, "https://", 8) == 0) return "https";
    if (strncmp(url, "stdio:", 6) == 0) return "stdio";
    return NULL;
}

#ifndef _WIN32

/* Extract the JSON body from a raw HTTP response, decoding chunked encoding
 * when present. Returns 0 on success. */
static int http_extract_body(char *raw, char *out, size_t out_cap) {
    char *body = strstr(raw, "\r\n\r\n");
    if (!body) return -11;
    body += 4;
    int is_chunked = (strstr(raw, "Transfer-Encoding: chunked") != NULL ||
                      strstr(raw, "transfer-encoding: chunked") != NULL);
    if (is_chunked) {
        size_t o = 0;
        char *c = body;
        while (*c && o + 1 < out_cap) {
            char *end = NULL;
            unsigned long sz = strtoul(c, &end, 16);
            if (!end || end == c || sz == 0) break;
            c = end;
            if (*c == '\r') c++;
            if (*c == '\n') c++;
            size_t take = sz;
            if (o + take >= out_cap) take = out_cap - 1 - o;
            memcpy(out + o, c, take);
            o += take;
            c += sz;
            if (*c == '\r') c++;
            if (*c == '\n') c++;
        }
        out[o] = '\0';
    } else {
        snprintf(out, out_cap, "%s", body);
    }
    /* Trim trailing whitespace/newlines. */
    size_t l = strlen(out);
    while (l > 0 && (out[l - 1] == '\n' || out[l - 1] == '\r' || out[l - 1] == ' ' || out[l - 1] == '\t')) out[--l] = '\0';
    return 0;
}

/* HTTP/HTTPS POST. tls=1 selects the dynamic TLS transport. */
static int mcp_post_http(const char *url, int tls, const char *jsonrpc_body, char *out, size_t out_cap) {
    const char *p = url + (tls ? 8 : 7);
    const char *slash = strchr(p, '/');
    char host[128] = {0};
    char path[256] = "/";
    int port = tls ? 443 : 80;
    const char *colon = strchr(p, ':');
    const char *host_end = (colon && (!slash || colon < slash)) ? colon : (slash ? slash : p + strlen(p));
    size_t hl = (size_t)(host_end - p);
    if (hl == 0 || hl >= sizeof(host)) return -3;
    memcpy(host, p, hl);
    host[hl] = '\0';
    if (colon && (!slash || colon < slash)) {
        int pv = atoi(colon + 1);
        if (pv <= 0 || pv > 65535) return -3;
        port = pv;
    }
    if (slash) snprintf(path, sizeof(path), "%s", slash);
    else snprintf(path, sizeof(path), "/");

    size_t blen = strlen(jsonrpc_body);
    size_t rcap = blen + 640;
    char *req = (char *)malloc(rcap);
    if (!req) return -7;
    int rlen = snprintf(req, rcap,
        "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
        "Accept: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
        path, host, port, blen, jsonrpc_body);
    if (rlen <= 0 || (size_t)rlen >= rcap) { free(req); return -8; }

    char *raw = (char *)malloc(262144);
    if (!raw) { free(req); return -10; }
    size_t tot = 0;
    int rc = 0;

    if (!tls) {
        struct addrinfo hints, *res = NULL;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        char pstr[16];
        snprintf(pstr, sizeof(pstr), "%d", port);
        if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) { free(req); free(raw); return -4; }
        int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (fd < 0) { freeaddrinfo(res); free(req); free(raw); return -5; }
        struct timeval tv = { 15, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
            close(fd); freeaddrinfo(res); free(req); free(raw); return -6;
        }
        freeaddrinfo(res);
        size_t sent = 0;
        while (sent < (size_t)rlen) {
            ssize_t n = send(fd, req + sent, (size_t)rlen - sent, 0);
            if (n <= 0) { close(fd); free(req); free(raw); return -9; }
            sent += (size_t)n;
        }
        while (tot + 1 < 262144) {
            ssize_t n = recv(fd, raw + tot, 262144 - 1 - tot, 0);
            if (n <= 0) break;
            tot += (size_t)n;
        }
        close(fd);
    } else {
        char terr[160] = {0};
        LilaTlsConn *conn = lila_tls_client_connect(host, (uint16_t)port, 15, terr, sizeof(terr));
        if (!conn) { free(req); free(raw); return -6; }
        if (lila_tls_write(conn, req, rlen) != rlen) {
            lila_tls_close(conn); free(req); free(raw); return -9;
        }
        while (tot + 1 < 262144) {
            int n = lila_tls_read(conn, raw + tot, (int)(262144 - 1 - tot));
            if (n <= 0) break;
            tot += (size_t)n;
        }
        lila_tls_close(conn);
    }
    raw[tot] = '\0';
    free(req);
    if (tot == 0) { free(raw); return -10; }
    rc = http_extract_body(raw, out, out_cap);
    free(raw);
    return rc;
}

/* Split a command string into argv on whitespace (fixed argv, no shell). */
static int split_argv(char *buf, char *argv[], int max_args) {
    int argc = 0;
    char *p = buf;
    while (*p && argc < max_args - 1) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        argv[argc++] = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
        if (*p) *p++ = '\0';
    }
    argv[argc] = NULL;
    return argc;
}

static void strip_trailing_ws(char *s) {
    size_t l = strlen(s);
    while (l > 0 && (s[l - 1] == '\n' || s[l - 1] == '\r' || s[l - 1] == ' ' || s[l - 1] == '\t')) s[--l] = '\0';
}

/* stdio transport: spawn `stdio:<cmd> [args...]`, send one JSON-RPC line, read
 * response lines until one looks like a complete JSON object (or the
 * read deadline expires), then terminate the child. */
static int mcp_post_stdio(const char *url, const char *jsonrpc_body, char *out, size_t out_cap) {
    const char *cmd = url + 6;
    if (!cmd || !*cmd) return -2;
    char cmdbuf[512];
    snprintf(cmdbuf, sizeof(cmdbuf), "%s", cmd);
    char *argv[32];
    int argc = split_argv(cmdbuf, argv, 32);
    if (argc == 0) return -2;

    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0) return -5;
    if (pipe(out_pipe) != 0) { close(in_pipe[0]); close(in_pipe[1]); return -5; }

    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        return -5;
    }
    if (pid == 0) {
        /* Child: stdin = parent->child pipe, stdout = child->parent pipe. */
        setpgid(0, 0);
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        execvp(argv[0], argv);
        _exit(127);
    }

    close(in_pipe[0]);
    close(out_pipe[1]);

    /* Send the request line. */
    size_t blen = strlen(jsonrpc_body);
    char *line = (char *)malloc(blen + 2);
    if (!line) { kill(-pid, SIGKILL); close(in_pipe[1]); close(out_pipe[0]); waitpid(pid, NULL, 0); return -7; }
    memcpy(line, jsonrpc_body, blen);
    line[blen] = '\n';
    size_t sent = 0;
    while (sent < blen + 1) {
        ssize_t n = write(in_pipe[1], line + sent, blen + 1 - sent);
        if (n <= 0) break;
        sent += (size_t)n;
    }
    free(line);
    /* Keep stdin open until we finish reading (some servers exit on stdin EOF
       before responding, others respond per line). */

    size_t o = 0;
    int got = 0;
    int flags = fcntl(out_pipe[0], F_GETFL, 0);
    if (flags >= 0) fcntl(out_pipe[0], F_SETFL, flags | O_NONBLOCK);
    char chunk[2048];
    for (int waited = 0; waited < 15000 && !got; ) {
        struct pollfd pfd = { out_pipe[0], POLLIN, 0 };
        int pr = poll(&pfd, 1, 100);
        waited += 100;
        if (pr <= 0) {
            if (pr == 0) {
                /* If the child already exited and produced nothing, stop. */
                int st = 0;
                if (waitpid(pid, &st, WNOHANG) == pid) {
                    /* Drain whatever remains. */
                    for (;;) {
                        ssize_t n = read(out_pipe[0], chunk, sizeof(chunk));
                        if (n <= 0) break;
                        size_t take = (size_t)n;
                        if (o + take >= out_cap) take = out_cap - 1 - o;
                        memcpy(out + o, chunk, take);
                        o += take;
                    }
                    break;
                }
            }
            continue;
        }
        ssize_t n = read(out_pipe[0], chunk, sizeof(chunk));
        if (n <= 0) continue;
        size_t take = (size_t)n;
        if (o + take >= out_cap) take = out_cap - 1 - o;
        memcpy(out + o, chunk, take);
        o += take;
        if (o + 1 < out_cap) {
            out[o] = '\0';
            strip_trailing_ws(out);
            /* A complete JSON object response is the first line starting with '{'
               that ends with '}' after trimming. */
            char *nl = strchr(out, '\n');
            if (nl) {
                *nl = '\0';
                strip_trailing_ws(out);
                if (out[0] == '{' && out[strlen(out) - 1] == '}') got = 1;
                else if (out[0] == '{' && strstr(out, "\"result\"") != NULL) got = 1;
            }
        }
    }
    out[o] = '\0';
    strip_trailing_ws(out);
    close(in_pipe[1]);
    close(out_pipe[0]);
    kill(-pid, SIGKILL);
    waitpid(pid, NULL, 0);
    if (out[0] == '\0') return -10;
    return 0;
}

int lila_mcp_client_post(const char *url, const char *jsonrpc_body, char *out, size_t out_cap) {
    if (!url || !jsonrpc_body || !out || out_cap < 64) return -1;
    out[0] = '\0';
    if (strncmp(url, "http://", 7) == 0) return mcp_post_http(url, 0, jsonrpc_body, out, out_cap);
    if (strncmp(url, "https://", 8) == 0) return mcp_post_http(url, 1, jsonrpc_body, out, out_cap);
    if (strncmp(url, "stdio:", 6) == 0) return mcp_post_stdio(url, jsonrpc_body, out, out_cap);
    return -2;
}

#else /* _WIN32 */

int lila_mcp_client_post(const char *url, const char *jsonrpc_body, char *out, size_t out_cap) {
    (void)url; (void)jsonrpc_body; (void)out; (void)out_cap;
    return -1;
}

#endif

int lila_mcp_client_list_tools(const char *url, char *out, size_t out_cap) {
    const char *body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}";
    return lila_mcp_client_post(url, body, out, out_cap);
}

int lila_mcp_client_call_tool(const char *url, const char *tool, const char *arguments_json,
                              char *out, size_t out_cap) {
    if (!tool || !tool[0]) return -1;
    char etool[256], *req = (char *)malloc(16384);
    if (!req) return -1;
    esc_json(tool, etool, sizeof(etool));
    const char *args = (arguments_json && arguments_json[0]) ? arguments_json : "{}";
    int n = snprintf(req, 16384,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"%s\",\"arguments\":%s}}",
        etool, args);
    int rc = (n > 0 && n < 16384) ? lila_mcp_client_post(url, req, out, out_cap) : -2;
    free(req);
    return rc;
}
