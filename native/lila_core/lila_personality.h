/*
 * lila_personality.h — Pure C11 Lila Behavioral Identity & Sliding Context Builder
 * Replaces `src/core/personality.py` and `src/core/context_engineering.py`.
 */

#ifndef LILA_PERSONALITY_H
#define LILA_PERSONALITY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_CTX_MAX_TURNS 16

typedef struct LilaTurn {
    int  is_user; /* 1=user, 0=assistant */
    char text[1024];
} LilaTurn;

typedef struct LilaContextWindow {
    LilaTurn turns[LILA_CTX_MAX_TURNS];
    int      count;
} LilaContextWindow;

void        lila_context_init(LilaContextWindow *ctx);
void        lila_context_push(LilaContextWindow *ctx, int is_user, const char *text);
const char *lila_personality_system_prompt(void);

/* Build ChatML prompt with optional live capability/hardware telemetry + sliding turn history */
int lila_context_build_chatml_ex(
    const LilaContextWindow *ctx,
    const char *extra_sys_ctx,
    const char *user_text,
    char *out_buf,
    size_t out_cap
);

int lila_context_build_chatml(
    const LilaContextWindow *ctx,
    const char *user_text,
    char *out_buf,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* LILA_PERSONALITY_H */
