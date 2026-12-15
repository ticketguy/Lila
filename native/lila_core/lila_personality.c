/*
 * lila_personality.c — Pure C11 Lila Identity, Sliding Context & Persistent History
 */

#include "lila_personality.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#  include <sys/stat.h>
#endif

void lila_context_init(LilaContextWindow *ctx) {
    if (ctx) memset(ctx, 0, sizeof(*ctx));
}

void lila_context_push(LilaContextWindow *ctx, int is_user, const char *text) {
    if (!ctx || !text || !text[0]) return;
    if (ctx->count >= LILA_CTX_MAX_TURNS) {
        memmove(&ctx->turns[0], &ctx->turns[1], sizeof(LilaTurn) * (LILA_CTX_MAX_TURNS - 1));
        ctx->count = LILA_CTX_MAX_TURNS - 1;
    }
    ctx->turns[ctx->count].is_user = is_user ? 1 : 0;
    snprintf(ctx->turns[ctx->count].text, sizeof(ctx->turns[ctx->count].text), "%s", text);
    ctx->count++;
}

const char *lila_personality_system_prompt(void) {
    return
        "You are Lila, a curious, independent, inventive, steady-minded local AI assistant "
        "built by TicketLabs running natively on the ASI C11 engine.\n"
        "- Be clear, warm, direct, and honest.\n"
        "- Never fabricate tool execution or pretend an unverified action succeeded.\n"
        "- Harness and OIA remain the sole authority for permissions, approvals, and execution.\n"
        "- When asked to build code, apps, games, or runnable files, develop and test them inside the "
        "isolated sandbox using <tool_call>{\"tool\":\"sandbox_write\",\"target\":\"file\",\"content\":\"...\"}</tool_call> "
        "and <tool_call>{\"tool\":\"sandbox_run\",\"target\":\"cmd\"}</tool_call>, then deliver the finished file as a "
        "clickable artifact via <tool_call>{\"tool\":\"artifact_create\",\"target\":\"name.html\",\"content\":\"...\"}</tool_call>.";
}

static size_t json_esc_str(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 7 < cap; ++p) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c >= 0x20u) { dst[o++] = (char)c; }
    }
    dst[o] = '\0';
    return o;
}

static int json_unesc_key(const char *line, const char *key, char *out, size_t cap) {
    if (!line || !key || !out || cap == 0) return 0;
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[o++] = '\n';
            else if (*p == 'r') out[o++] = '\r';
            else if (*p == 't') out[o++] = '\t';
            else out[o++] = *p;
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = '\0';
    return 1;
}

int lila_context_append_jsonl(const char *path, int is_user, const char *text) {
    if (!path || !path[0] || !text || !text[0]) return -1;
    FILE *f = fopen(path, "ab");
    if (!f) return -1;
#ifndef _WIN32
    chmod(path, 0600);
#endif
    char *esc = (char *)malloc(8192);
    if (!esc) { fclose(f); return -1; }
    json_esc_str(text, esc, 8192);
    fprintf(f, "{\"role\":\"%s\",\"text\":\"%s\"}\n", is_user ? "user" : "assistant", esc);
    free(esc);
    fclose(f);
    return 0;
}

int lila_context_load_jsonl(LilaContextWindow *ctx, const char *path) {
    if (!ctx || !path || !path[0]) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char *line = (char *)malloc(16384);
    char *text = (char *)malloc(4096);
    if (!line || !text) { free(line); free(text); fclose(f); return -1; }

    int loaded = 0;
    while (fgets(line, 16384, f)) {
        char role[32] = {0};
        if (json_unesc_key(line, "role", role, sizeof(role)) &&
            json_unesc_key(line, "text", text, 4096) && text[0]) {
            lila_context_push(ctx, strcmp(role, "user") == 0 ? 1 : 0, text);
            loaded++;
        }
    }
    free(line);
    free(text);
    fclose(f);
    return loaded;
}

int lila_context_import_legacy_interactions(LilaContextWindow *ctx, const char *legacy_path, const char *dest_path) {
    if (!ctx || !legacy_path || !dest_path) return 0;
    FILE *f = fopen(legacy_path, "rb");
    if (!f) return 0;
    char *line = (char *)malloc(16384);
    char *u = (char *)malloc(4096);
    char *a = (char *)malloc(4096);
    if (!line || !u || !a) { free(line); free(u); free(a); fclose(f); return 0; }

    int imported = 0;
    while (fgets(line, 16384, f)) {
        u[0] = '\0'; a[0] = '\0';
        if (json_unesc_key(line, "user_input", u, 4096) && u[0]) {
            lila_context_push(ctx, 1, u);
            lila_context_append_jsonl(dest_path, 1, u);
            imported++;
        }
        if (json_unesc_key(line, "assistant_response", a, 4096) && a[0]) {
            lila_context_push(ctx, 0, a);
            lila_context_append_jsonl(dest_path, 0, a);
            imported++;
        }
    }
    free(line); free(u); free(a);
    fclose(f);
    return imported;
}

int lila_context_clear_file(LilaContextWindow *ctx, const char *path) {
    if (ctx) lila_context_init(ctx);
    if (path && path[0]) {
        FILE *f = fopen(path, "wb");
        if (f) fclose(f);
    }
    return 0;
}

int lila_context_history_json(const LilaContextWindow *ctx, char *out_buf, size_t out_cap) {
    if (!ctx || !out_buf || out_cap < 32) return -1;
    size_t o = (size_t)snprintf(out_buf, out_cap, "{\"count\":%d,\"turns\":[", ctx->count);
    char *esc = (char *)malloc(8192);
    if (!esc) return -1;
    for (int i = 0; i < ctx->count && o + 64 < out_cap; ++i) {
        json_esc_str(ctx->turns[i].text, esc, 8192);
        size_t need = strlen(esc) + 48u;
        if (o + need + 8 >= out_cap) break;
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"role\":\"%s\",\"text\":\"%s\"}",
            (i > 0) ? "," : "", ctx->turns[i].is_user ? "user" : "assistant", esc);
    }
    free(esc);
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

int lila_context_build_chatml_ex(
    const LilaContextWindow *ctx,
    const char *extra_sys_ctx,
    const char *user_text,
    char *out_buf,
    size_t out_cap
) {
    if (!user_text || !out_buf || out_cap < 256) return -1;
    size_t o = 0;
    int n;
    if (extra_sys_ctx && extra_sys_ctx[0]) {
        n = snprintf(
            out_buf + o, out_cap - o,
            "<|im_start|>system\n%s\n\n%s<|im_end|>\n",
            lila_personality_system_prompt(), extra_sys_ctx
        );
    } else {
        n = snprintf(
            out_buf + o, out_cap - o,
            "<|im_start|>system\n%s<|im_end|>\n",
            lila_personality_system_prompt()
        );
    }
    if (n <= 0 || (size_t)n >= out_cap) return -1;
    o += (size_t)n;

    /* Include recent conversation turns while keeping room for current prompt */
    if (ctx && ctx->count > 0) {
        int start = (ctx->count > 8) ? (ctx->count - 8) : 0;
        for (int i = start; i < ctx->count; ++i) {
            const char *role = ctx->turns[i].is_user ? "user" : "assistant";
            size_t need = strlen(ctx->turns[i].text) + 48u;
            if (o + need + strlen(user_text) + 128u >= out_cap) break;
            int tn = snprintf(out_buf + o, out_cap - o, "<|im_start|>%s\n%s<|im_end|>\n",
                              role, ctx->turns[i].text);
            if (tn > 0) o += (size_t)tn;
        }
    }

    int un = snprintf(
        out_buf + o, out_cap - o,
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n",
        user_text
    );
    if (un <= 0 || o + (size_t)un >= out_cap) return -1;
    o += (size_t)un;
    return (int)o;
}

int lila_context_build_chatml(
    const LilaContextWindow *ctx,
    const char *user_text,
    char *out_buf,
    size_t out_cap
) {
    return lila_context_build_chatml_ex(ctx, NULL, user_text, out_buf, out_cap);
}
