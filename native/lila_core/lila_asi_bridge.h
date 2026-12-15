/*
 * lila_asi_bridge.h — Pure C11 Dynamic Bridge to liblila_asi.so / lila_asi.dll
 *
 * Loads the compiled ASI v2.6/v2.7 engine dynamically at runtime via dlopen /
 * LoadLibrary without modifying a single byte inside source/engine/asi/.
 * Runs tokenization, batch prefill, streaming token decode, and cancellation
 * directly in C11 with zero Python overhead.
 */

#ifndef LILA_ASI_BRIDGE_H
#define LILA_ASI_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaAsiBridge LilaAsiBridge;

typedef struct {
    const char *lib_path;     /* e.g. /home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so */
    const char *model_path;   /* e.g. /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi */
    uint32_t    max_ctx;      /* default 2048 */
    uint32_t    n_threads;    /* default 2 */
} LilaAsiBridgeConfig;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t gen_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   tok_per_sec;
    int      cancelled;
} LilaAsiGenStats;

typedef void (*LilaAsiTokenCallback)(const char *utf8_piece, size_t len, void *user_ctx);

LilaAsiBridge *lila_asi_bridge_open(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap);
void           lila_asi_bridge_close(LilaAsiBridge *b);

int            lila_asi_bridge_is_ready(const LilaAsiBridge *b);
const char    *lila_asi_bridge_model_name(const LilaAsiBridge *b);

/* Attach transient verified capability/hardware telemetry for the next chat turn (NULL to clear) */
void           lila_asi_bridge_set_transient_context(LilaAsiBridge *b, const char *ctx_text);

/* Generate a chat reply in pure C11. Optional on_token streams UTF-8 pieces live. */
int lila_asi_bridge_chat(
    LilaAsiBridge *b,
    const char *user_text,
    uint32_t max_new_tokens,
    float temperature,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    char *out_response,
    size_t out_cap,
    LilaAsiGenStats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* LILA_ASI_BRIDGE_H */
