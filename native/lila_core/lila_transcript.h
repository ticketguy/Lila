/*
 * lila_transcript.h — Append-only typed transcript for the Lila harness
 *
 * The transcript is the single source of model context. Providers render from
 * it; rounds append to it. It replaces the per-round `cur_prompt` overwrite
 * that made the agent forget its own tool calls and results.
 *
 * Roles: system, user, assistant (text + tool_calls[]), tool_result (with
 * call_id, tool, status, body, handle, truncation flag, trust), summary
 * (compaction output), steering (mid-flight user correction).
 */
#ifndef LILA_TRANSCRIPT_H
#define LILA_TRANSCRIPT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_TR_MAX_CALLS 12
#define LILA_TR_CALL_ARGS_CAP 4096

typedef enum {
    LILA_MSG_SYSTEM = 1,
    LILA_MSG_USER,
    LILA_MSG_ASSISTANT,
    LILA_MSG_TOOL_RESULT,
    LILA_MSG_SUMMARY,
    LILA_MSG_STEERING
} LilaMsgKind;

typedef enum {
    LILA_TRUST_OWNER = 0,   /* user / system */
    LILA_TRUST_TOOL,        /* trusted local tool output */
    LILA_TRUST_UNTRUSTED    /* web, screen text, device messages */
} LilaTrust;

typedef struct {
    char call_id[48];
    char tool[64];
    char arguments[LILA_TR_CALL_ARGS_CAP]; /* JSON object string */
} LilaTranscriptCall;

typedef struct {
    LilaMsgKind       kind;
    LilaTrust         trust;
    uint64_t          seq;
    uint64_t          ts_ms;
    char             *text;       /* owned; may be NULL */
    LilaTranscriptCall *calls;    /* owned; assistant only */
    int               call_count;
    char              call_id[48]; /* tool_result */
    char              tool[64];
    char              status[24];
    char              handle[64];
    int               truncated;
} LilaTranscriptMsg;

typedef struct LilaTranscript {
    LilaTranscriptMsg *msgs;
    int                count;
    int                cap;
    uint64_t           next_seq;
} LilaTranscript;

void lila_transcript_init(LilaTranscript *t);
void lila_transcript_free(LilaTranscript *t);
int  lila_transcript_count(const LilaTranscript *t);
const LilaTranscriptMsg *lila_transcript_get(const LilaTranscript *t, int index);

int lila_transcript_append_system(LilaTranscript *t, const char *text);
int lila_transcript_append_user(LilaTranscript *t, const char *text, LilaTrust trust);
int lila_transcript_append_assistant(LilaTranscript *t, const char *text,
                                     const LilaTranscriptCall *calls, int call_count);
int lila_transcript_append_tool_result(LilaTranscript *t, const char *call_id,
                                       const char *tool, const char *status,
                                       const char *body, const char *handle,
                                       int truncated, LilaTrust trust);
int lila_transcript_append_summary(LilaTranscript *t, const char *text);
int lila_transcript_append_steering(LilaTranscript *t, const char *text);

/* chars/4 plus per-message overhead; provider-agnostic estimate. */
int lila_transcript_estimate_tokens(const LilaTranscript *t);

/* Provider renderers. Each writes a complete payload segment:
 *   openai   -> JSON array of messages [{role, content, tool_calls...}]
 *   anthropic-> JSON array of messages with content blocks (tool_use/tool_result)
 *   chatml   -> ChatML text with <tool_call> tags (local ASI style)
 * Return bytes written, or -1 if the output buffer is too small. */
int lila_transcript_render_openai(const LilaTranscript *t, char *out, size_t cap);
int lila_transcript_render_anthropic(const LilaTranscript *t, char *out, size_t cap);
int lila_transcript_render_chatml(const LilaTranscript *t, char *out, size_t cap);

/* Compact human/LLM-readable transcript for the live local prompt history. */
int lila_transcript_render_plain(const LilaTranscript *t, char *out, size_t cap);

/* Durability: one JSON object per line. */
int lila_transcript_save_jsonl(const LilaTranscript *t, const char *path);
int lila_transcript_load_jsonl(LilaTranscript *t, const char *path);

/* Compaction: fold the oldest non-system messages into one SUMMARY entry,
 * keeping the `keep_last` most recent messages and all system messages. */
int lila_transcript_fold_older(LilaTranscript *t, int keep_last, const char *summary_text);

const char *lila_msg_kind_str(LilaMsgKind k);

#ifdef __cplusplus
}
#endif

#endif /* LILA_TRANSCRIPT_H */
