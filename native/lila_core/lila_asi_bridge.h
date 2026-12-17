/*
 * lila_asi_bridge.h — Pure C11 Dynamic Bridge to liblila_asi.so / lila_asi.dll
 *
 * Loads the compiled ASI v2.7 engine dynamically at runtime via dlopen /
 * LoadLibrary without modifying a single byte inside source/engine/asi/.
 * Supports dynamic engine/cartridge metadata inspection, prefix KV-cache reuse,
 * unlimited context-bounded generation, and live token streaming.
 */

#ifndef LILA_ASI_BRIDGE_H
#define LILA_ASI_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include "lila_personality.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaAsiBridge LilaAsiBridge;

typedef struct {
    const char *lib_path;     /* e.g. /home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so */
    const char *model_path;   /* e.g. /home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi */
    uint32_t    max_ctx;      /* default 4096 */
    uint32_t    n_threads;    /* default 2 */
} LilaAsiBridgeConfig;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t gen_tokens;
    double   prefill_ms;
    double   decode_ms;
    double   tok_per_sec;
    int      cancelled;
    int      prefix_reused;
} LilaAsiGenStats;

typedef struct {
    char     engine_version[16];     /* dynamically probed from liblila_asi.so ("2.7.0" / "2.6.0") */
    uint32_t cartridge_version;      /* AsiV2Header.version from .asi header */
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t max_ctx;
    uint64_t total_size_mb;
    int      prefix_cache_ready;
    char     model_name[128];
    int      has_asiv;
    char     asiv_path[256];
} LilaAsiMeta;

typedef void (*LilaAsiTokenCallback)(const char *utf8_piece, size_t len, void *user_ctx);

LilaAsiBridge *lila_asi_bridge_open(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap);
void           lila_asi_bridge_close(LilaAsiBridge *b);

int            lila_asi_bridge_is_ready(const LilaAsiBridge *b);
const char    *lila_asi_bridge_model_name(const LilaAsiBridge *b);
void           lila_asi_bridge_meta(const LilaAsiBridge *b, LilaAsiMeta *out);

/* Attach transient verified capability/hardware telemetry for the next chat turn (NULL to clear) */
void           lila_asi_bridge_set_transient_context(LilaAsiBridge *b, const char *ctx_text);

/* Describe a base64-encoded image using the loaded .asiv vision cartridge or a structured fallback */
int            lila_asi_bridge_describe_image(LilaAsiBridge *b, const char *image_b64, char *out_desc, size_t out_cap);

/* Generate a chat reply in pure C11.
 * - ctx: optional persistent LilaContextWindow (NULL uses internal bridge context).
 * - max_new_tokens: 0 = unlimited up to remaining context window.
 * - on_token: optional streaming callback per decoded UTF-8 piece.
 */
int lila_asi_bridge_chat_ex(
    LilaAsiBridge *b,
    LilaContextWindow *ctx,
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

/* Lock-free parallel generation using a fresh per-call AsiSession and logits buffer
 * while sharing read-only model weights and tokenizer. Does not touch b->session or b->logits.
 */
int lila_asi_bridge_chat_parallel(
    LilaAsiBridge *b,
    LilaContextWindow *ctx,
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
