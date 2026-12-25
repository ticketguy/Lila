/*
 * lila_handlers.c — Registry-native catalog handlers (typed arguments)
 */
#include "lila_handlers.h"
#include "../lila_sandbox/lila_sandbox.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#  include <dirent.h>
#  include <sys/stat.h>
#else
#  include <windows.h>
#  include <direct.h>
#endif

/* ------------------------------------------------------------------ */
/* tiny JSON argument helpers                                         */
/* ------------------------------------------------------------------ */

static int hl_find_value(const char *json, const char *key, const char **out) {
    if (!json || !key || !out) return 0;
    char pat[64];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    *out = p;
    return 1;
}

static int hl_get_string(const char *json, const char *key, char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';
    const char *p = NULL;
    if (!hl_find_value(json, key, &p) || *p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n': out[o++] = '\n'; break;
                case 'r': out[o++] = '\r'; break;
                case 't': out[o++] = '\t'; break;
                case 'u': {
                    int v = 0, ok = 1;
                    for (int k = 1; k <= 4; ++k) {
                        char c = p[k];
                        int h = (c >= '0' && c <= '9') ? c - '0' :
                                (c >= 'a' && c <= 'f') ? c - 'a' + 10 :
                                (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
                        if (h < 0) { ok = 0; break; }
                        v = (v << 4) | h;
                    }
                    if (ok) {
                        p += 4;
                        if (v < 0x80) out[o++] = (char)v;
                        else if (o + 1 < cap) out[o++] = '?';
                    } else {
                        out[o++] = 'u';
                    }
                    break;
                }
                default: out[o++] = *p; break;
            }
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = '\0';
    return 1;
}

static long hl_get_int(const char *json, const char *key, long def_val) {
    const char *p = NULL;
    if (!hl_find_value(json, key, &p)) return def_val;
    if (*p != '-' && !isdigit((unsigned char)*p)) return def_val;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    return (end == p) ? def_val : v;
}

static void hl_json_escape(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && o + 8 < cap; ++p) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') { dst[o++] = '\\'; dst[o++] = (char)c; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20u) { int n = snprintf(dst + o, cap - o, "\\u%04x", (unsigned)c); if (n > 0) o += (size_t)n; }
        else if (c >= 0x20u) dst[o++] = (char)c;
    }
    dst[o] = '\0';
}

static void hl_trace(void *ctx, const char *tool, const char *status, int verified, int exit_code, uint64_t ms) {
    LilaToolHandlerCtx *hc = (LilaToolHandlerCtx *)ctx;
    if (hc && hc->trace) hc->trace(hc->harness, tool, status, verified, exit_code, ms);
}

/* Windows drive paths map to /mnt/<drive>/ on WSL/Linux; passthrough elsewhere. */
static void hl_translate_path(const char *in, char *out, size_t cap) {
    if (!in || !out || cap == 0) return;
#ifndef _WIN32
    if (isalpha((unsigned char)in[0]) && in[1] == ':' && (in[2] == '\\' || in[2] == '/')) {
        size_t o = (size_t)snprintf(out, cap, "/mnt/%c/", tolower((unsigned char)in[0]));
        for (const char *p = in + 3; *p && o + 1 < cap; ++p) out[o++] = (*p == '\\') ? '/' : *p;
        out[o] = '\0';
        return;
    }
#endif
    snprintf(out, cap, "%s", in);
}

/* ------------------------------------------------------------------ */
/* file_read: typed offset/length, secret redaction                   */
/* ------------------------------------------------------------------ */

static int h_file_read(const char *args_json, void *ctx, char *out, size_t out_cap, int *out_truncated) {
    uint64_t t0 = lila_hal_now_ms();
    if (out_truncated) *out_truncated = 0;
    char target[512] = {0};
    if (!hl_get_string(args_json, "target", target, sizeof(target)) || !target[0]) {
        if (!hl_get_string(args_json, "path", target, sizeof(target)) || !target[0]) {
            snprintf(out, out_cap, "{\"ok\":false,\"error\":\"missing_target\"}");
            return -1;
        }
    }
    long offset = hl_get_int(args_json, "offset", 0);
    long length = hl_get_int(args_json, "length", 8192);
    if (offset < 0) offset = 0;
    if (length <= 0) length = 8192;
    if ((size_t)length > out_cap - 1) length = (long)(out_cap - 1);
    char path[512];
    hl_translate_path(target, path, sizeof(path));

    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(out, out_cap, "file_read_error: cannot open %s", path);
        hl_trace(ctx, "file_read", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    if (offset > 0 && fseek(f, offset, SEEK_SET) != 0) {
        fclose(f);
        snprintf(out, out_cap, "file_read_error: cannot seek %s", path);
        hl_trace(ctx, "file_read", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    size_t cap = ((size_t)length < 65536u) ? (size_t)length : 65536u;
    char *raw = (char *)malloc(cap + 1);
    if (!raw) { fclose(f); snprintf(out, out_cap, "{\"ok\":false,\"error\":\"oom\"}"); return -1; }
    size_t n = fread(raw, 1, cap, f);
    int more = (fgetc(f) != EOF);
    fclose(f);
    raw[n] = '\0';
    if (out_truncated && more) *out_truncated = 1;
    int det = 0;
    if (lila_sandbox_redact_secrets(raw, out, out_cap, &det) < 0) {
        snprintf(out, out_cap, "%.*s", (int)(out_cap - 1), raw);
    }
    free(raw);
    hl_trace(ctx, "file_read", "ok", 1, 0, lila_hal_now_ms() - t0);
    return 0;
}

/* ------------------------------------------------------------------ */
/* file_list: typed limit                                              */
/* ------------------------------------------------------------------ */

static int h_file_list(const char *args_json, void *ctx, char *out, size_t out_cap, int *out_truncated) {
    uint64_t t0 = lila_hal_now_ms();
    if (out_truncated) *out_truncated = 0;
    char target[512] = {0};
    if (!hl_get_string(args_json, "target", target, sizeof(target)) || !target[0]) snprintf(target, sizeof(target), ".");
    long limit = hl_get_int(args_json, "limit", 100);
    if (limit <= 0) limit = 100;
    if (limit > 1000) limit = 1000;
    char path[512];
    hl_translate_path(target, path, sizeof(path));
    out[0] = '\0';
    size_t o = 0;
    int cnt = 0;
    int trunc = 0;
#ifdef _WIN32
    char pat[600];
    snprintf(pat, sizeof(pat), "%s/*", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) {
        snprintf(out, out_cap, "file_list_error: cannot open %s", path);
        hl_trace(ctx, "file_list", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
        if (cnt >= (int)limit) { trunc = 1; break; }
        if (o + 300 >= out_cap) { trunc = 1; break; }
        o += (size_t)snprintf(out + o, out_cap - o, "%s%s", fd.cFileName,
                              (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? "/\n" : "\n");
        cnt++;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(path);
    if (!d) {
        snprintf(out, out_cap, "file_list_error: cannot open %s", path);
        hl_trace(ctx, "file_list", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        if (cnt >= (int)limit) { trunc = 1; break; }
        if (o + 300 >= out_cap) { trunc = 1; break; }
        char full[1024];
        snprintf(full, sizeof(full), "%.500s/%.255s", path, e->d_name);
        struct stat st;
        int is_dir = (stat(full, &st) == 0 && S_ISDIR(st.st_mode));
        o += (size_t)snprintf(out + o, out_cap - o, "%s%s\n", e->d_name, is_dir ? "/" : "");
        cnt++;
    }
    closedir(d);
#endif
    if (out_truncated && trunc) *out_truncated = 1;
    hl_trace(ctx, "file_list", "ok", 1, 0, lila_hal_now_ms() - t0);
    return 0;
}

/* ------------------------------------------------------------------ */
/* result_read: typed offset/length or content "offset:length"        */
/* ------------------------------------------------------------------ */

static int h_result_read(const char *args_json, void *ctx, char *out, size_t out_cap, int *out_truncated) {
    uint64_t t0 = lila_hal_now_ms();
    if (out_truncated) *out_truncated = 0;
    char target[128] = {0}, content[64] = {0};
    if (!hl_get_string(args_json, "target", target, sizeof(target)) || !target[0]) {
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"missing_target\"}");
        return -1;
    }
    if (strncmp(target, "res_", 4) != 0) {
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"invalid_result_handle\"}");
        hl_trace(ctx, "result_read", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    for (const char *q = target; *q; ++q) {
        if (!(isalnum((unsigned char)*q) || *q == '_')) {
            snprintf(out, out_cap, "{\"ok\":false,\"error\":\"invalid_result_handle\"}");
            hl_trace(ctx, "result_read", "error", 0, -1, lila_hal_now_ms() - t0);
            return -1;
        }
    }
    long offset = hl_get_int(args_json, "offset", -1);
    long length = hl_get_int(args_json, "length", -1);
    if (hl_get_string(args_json, "content", content, sizeof(content)) && content[0]) {
        long a = 0, b = 0;
        if (sscanf(content, "%ld:%ld", &a, &b) == 2) {
            if (offset < 0) offset = a;
            if (length < 0) length = b;
        } else if (sscanf(content, "%ld", &a) == 1) {
            if (offset < 0) offset = a;
        }
    }
    if (offset < 0) offset = 0;
    if (length <= 0 || length > 65536) length = 16384;
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = getenv("USERPROFILE");
    if (!home || !home[0]) {
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"home_unavailable\"}");
        return -1;
    }
    char rpath[512];
    snprintf(rpath, sizeof(rpath), "%.255s/.local/share/lila/results/%.120s.out", home, target);
    FILE *rf = fopen(rpath, "rb");
    if (!rf) {
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"result_not_found\"}");
        hl_trace(ctx, "result_read", "error", 0, -1, lila_hal_now_ms() - t0);
        return -1;
    }
    if (offset > 0 && fseek(rf, offset, SEEK_SET) != 0) {
        fclose(rf);
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"invalid_offset\"}");
        return -1;
    }
    size_t cap = (size_t)length;
    if (cap > 16384u) cap = 16384u;
    char *rb = (char *)calloc(1, cap + 1);
    char *esc = (char *)calloc(1, cap * 2 + 64);
    if (!rb || !esc) {
        free(rb); free(esc); fclose(rf);
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"oom\"}");
        return -1;
    }
    size_t got = fread(rb, 1, cap, rf);
    int more = (fgetc(rf) != EOF);
    fclose(rf);
    rb[got] = '\0';
    int det = 0;
    char *red = (char *)calloc(1, cap + 1);
    if (red) {
        lila_sandbox_redact_secrets(rb, red, cap + 1, &det);
        snprintf(esc, cap * 2 + 60, "%s", red);
        free(red);
    } else {
        snprintf(esc, cap * 2 + 60, "%s", rb);
    }
    char *jesc = (char *)calloc(1, cap * 2 + 128);
    if (jesc) {
        hl_json_escape(esc, jesc, cap * 2 + 128);
        snprintf(out, out_cap,
                 "{\"ok\":true,\"handle\":\"%s\",\"offset\":%ld,\"truncated\":%s,\"content\":\"%s\"}",
                 target, offset, more ? "true" : "false", jesc);
        free(jesc);
    } else {
        snprintf(out, out_cap, "{\"ok\":false,\"error\":\"oom\"}");
    }
    free(rb); free(esc);
    if (out_truncated && more) *out_truncated = 1;
    hl_trace(ctx, "result_read", "ok", 1, 0, lila_hal_now_ms() - t0);
    return 0;
}

int lila_tool_handlers_attach(LilaToolRegistry *r) {
    if (!r) return 0;
    int n = 0;
    n += (lila_registry_bind_handler(r, "file_read", h_file_read) == 0);
    n += (lila_registry_bind_handler(r, "file_list", h_file_list) == 0);
    n += (lila_registry_bind_handler(r, "result_read", h_result_read) == 0);
    return n;
}
