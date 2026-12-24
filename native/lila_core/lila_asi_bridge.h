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
    const char *lib_path;     /* optional; NULL/empty resolves via lila_asi_bridge_discover_lib */
    const char *model_path;   /* optional; NULL/empty resolves via lila_asi_bridge_discover_model */
    uint32_t    max_ctx;      /* default 4096 */
    uint32_t    n_threads;    /* default 2 */
} LilaAsiBridgeConfig;

/* Model-agnostic discovery. No model or library filename is baked into the
 * harness: the caller may pass an explicit path (CLI flag / LILA_ASI_LIB /
 * LILA_ASI_PATH), otherwise these walk standard locations and a single
 * configured model directory.
 *   lib  : LILA_ASI_LIB, exe_dir/engine/asi, exe_dir, cwd/engine/asi, cwd,
 *          LILA_HOME/engine/asi, /usr/local/lib, /usr/lib.
 *   model: LILA_ASI_PATH, LILA_MODEL_DIR (first .asi), exe_dir/models,
 *          exe_dir/../models, cwd/models, cwd/../models, LILA_HOME/models,
 *          HOME/workspaces/lila/models, HOME/.local/share/lila/models.
 * Returns 0 and writes a usable path, or -1 when none is found. */
int lila_asi_bridge_discover_lib(char *out, size_t cap);
int lila_asi_bridge_discover_model(char *out, size_t cap);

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

/* Set maximum thinking tokens per turn before closing </think> (0 = default 4000) */
void           lila_asi_bridge_set_think_budget(LilaAsiBridge *b, uint32_t budget);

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
