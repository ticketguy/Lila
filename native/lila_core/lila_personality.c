/*
 * lila_personality.c — Pure C11 Lila Identity & Sliding Context Builder
 */

#include "lila_personality.h"
#include <stdio.h>
#include <string.h>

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
        "- Harness and OIA remain the sole authority for permissions, approvals, and execution.";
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
        int start = (ctx->count > 6) ? (ctx->count - 6) : 0;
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
