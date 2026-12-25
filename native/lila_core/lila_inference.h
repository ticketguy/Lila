/*
 * lila_inference.h — Provider-Neutral Pure-C11 Inference Interface
 *
 * Separates Lila's orchestration, policy, approvals, and sandbox execution
 * from any specific model backend. ASI is native backend #1; any
 * OpenAI-compatible local or hosted endpoint (with optional API key) plugs
 * into the exact same ABI.
 */

#ifndef LILA_INFERENCE_H
#define LILA_INFERENCE_H

#include <stddef.h>
#include <stdint.h>
#include "lila_asi_bridge.h"
#include "lila_personality.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_INFER_MAX_TOOL_CALLS 12

#define LILA_INFER_CAP_STREAMING    (1u << 0)
#define LILA_INFER_CAP_NATIVE_TOOLS (1u << 1)
#define LILA_INFER_CAP_PREFIX_CACHE (1u << 2)
#define LILA_INFER_CAP_LOCAL        (1u << 3)

typedef struct {
    char tool[64];
    char target[256];
    char content[16384];
    char call_id[64];
    char arguments[4096]; /* raw JSON arguments object emitted by the provider (Tool ABI) */
} LilaInferToolCall;

typedef struct {
    char              *text;
    size_t             text_cap;
    LilaInferToolCall  tool_calls[LILA_INFER_MAX_TOOL_CALLS];
    int                tool_call_count;
    uint32_t           prompt_tokens;
    uint32_t           gen_tokens;
    double             prefill_ms;
    double             decode_ms;
    double             tok_per_sec;
    int                prefix_reused;
    int                cancelled;
    int                malformed_tool_call;
    char               finish_reason[24];
    char               error[128];
    char               thought_summary[8192];
} LilaInferResult;

typedef struct {
    char     provider[32];        /* "asi", "openai_compat", "none" */
    char     engine_version[16];
    char     model_name[128];
    char     endpoint[160];
    uint32_t caps;
    int      ready;
    uint32_t cartridge_version;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint64_t model_size_mb;
    int      prefix_cache_ready;
    int      has_asiv;
} LilaInferInfo;

typedef struct LilaTranscript LilaTranscript;

typedef struct {
    uint32_t    max_new_tokens;      /* 0 = provider/context default */
    uint32_t    think_budget;        /* 0 = bridge default (4000); >0 caps <think> tokens */
    float       temperature;
    int         enable_tools;
    const char *image_base64;        /* optional base64 PNG for vision-capable models */
    int         parallel_worker;     /* 1 = use lock-free parallel ASI session */
    uint64_t    request_id;           /* stable across retries of this inference turn */
    /* Optional typed transcript: when set and the provider supports native tool
     * messages (OpenAI tool_calls/tool, Anthropic tool_use/tool_result), the
     * transcript is rendered as native provider messages instead of plain text.
     * When NULL (or on the local ASI text protocol) the plain-text path is used. */
    const LilaTranscript *transcript;
    int         prompt_cache;        /* 1 = emit provider prompt-cache hints (default on) */
    const char *cache_key;           /* optional stable prefix key (OpenAI prompt_cache_key) */
    void      (*on_stream_action)(const char *tool, const char *target, const char *content, void *ctx);
    void       *stream_action_ctx;
    void      (*on_thought)(const char *utf8_piece, size_t len, void *ctx);
    void       *thought_ctx;
} LilaInferParams;

typedef struct LilaInference LilaInference;

typedef struct {
    int  (*is_ready)(const LilaInference *inf);
    void (*get_info)(const LilaInference *inf, LilaInferInfo *out);
    void (*set_transient_context)(LilaInference *inf, const char *ctx_text);
    int  (*chat)(
        LilaInference *inf,
        LilaContextWindow *ctx,
        const char *user_text,
        const LilaInferParams *params,
        const volatile int *cancel_flag,
        LilaAsiTokenCallback on_token,
        void *user_ctx,
        LilaInferResult *out_res
    );
    void (*destroy)(LilaInference *inf);
} LilaInferVTable;

struct LilaInference {
    const LilaInferVTable *vt;
    void                  *impl;
};

typedef struct {
    const char *base_url;    /* Any http:// or https:// OpenAI-compatible base URL */
    const char *model;       /* Model identifier */
    const char *api_key;     /* Optional Bearer API key (NULL or "" omits header) */
    int         timeout_sec; /* Request timeout (default 120) */
} LilaOpenAiCompatConfig;

typedef struct {
    const char *base_url;          /* Optional; default "https://api.anthropic.com/v1" */
    const char *model;             /* e.g. "claude-sonnet-4-20250514" */
    const char *api_key;           /* x-api-key header */
    const char *anthropic_version; /* Optional; default "2023-06-01" */
    int         timeout_sec;       /* Request timeout (default 120) */
} LilaAnthropicConfig;

LilaInference *lila_infer_open_asi(const LilaAsiBridgeConfig *cfg, char *err_buf, size_t err_cap);
LilaInference *lila_infer_open_openai_compat(const LilaOpenAiCompatConfig *cfg, char *err_buf, size_t err_cap);
LilaInference *lila_infer_open_anthropic(const LilaAnthropicConfig *cfg, char *err_buf, size_t err_cap);

int  lila_infer_is_ready(const LilaInference *inf);
void lila_infer_get_info(const LilaInference *inf, LilaInferInfo *out);
void lila_infer_set_transient_context(LilaInference *inf, const char *ctx_text);
int  lila_infer_chat(
    LilaInference *inf,
    LilaContextWindow *ctx,
    const char *user_text,
    const LilaInferParams *params,
    const volatile int *cancel_flag,
    LilaAsiTokenCallback on_token,
    void *user_ctx,
    LilaInferResult *out_res
);
void lila_infer_close(LilaInference *inf);
int  lila_infer_fast_decide(LilaInference *inf, const char *question, char *out_verdict, size_t cap);

/* Streaming and post-process <think>...</think> splitter helpers. */
typedef struct {
    LilaAsiTokenCallback on_reply;
    void                *reply_ctx;
    LilaAsiTokenCallback on_thought;
    void                *thought_ctx;
    char                *thought_summary;
    size_t               thought_summary_cap;
    int                  in_think;
    int                  trim_leading_ws;
    char                 pending[16];
    size_t               pending_len;
} LilaThinkSplitter;

void lila_infer_think_splitter_init(
    LilaThinkSplitter *sp,
    LilaAsiTokenCallback on_reply,
    void *reply_ctx,
    LilaAsiTokenCallback on_thought,
    void *thought_ctx,
    char *thought_summary,
    size_t thought_summary_cap
);
void lila_infer_think_splitter_feed(LilaThinkSplitter *sp, const char *piece, size_t len);
void lila_infer_think_splitter_flush(LilaThinkSplitter *sp);
void lila_infer_split_think_text(char *text, char *thought_out, size_t thought_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_INFERENCE_H */
