/*
 * lila_conversation.h — Persistent conversation events & context reconstruction
 *
 * Raw conversation history is an append-only event log (JSONL). Threads are
 * logically separated but semantically connected: context reconstruction takes
 * recent events of the active thread plus relevant events from other threads.
 * Conversation history, extracted memory (Ember Diaries), and assembled
 * context are separate layers.
 */
#ifndef LILA_CONVERSATION_H
#define LILA_CONVERSATION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_CONV_EVENT_ID_CAP 24
#define LILA_CONV_THREAD_CAP 48
#define LILA_CONV_SESSION_CAP 48
#define LILA_CONV_ROLE_CAP 16
#define LILA_CONV_META_CAP 48
#define LILA_CONV_TOOL_CAP 48
#define LILA_CONV_TARGET_CAP 128
#define LILA_CONV_STATUS_CAP 24
#define LILA_CONV_CONTENT_CAP 2048
#define LILA_CONV_PATH_CAP 512

typedef struct {
    char     id[LILA_CONV_EVENT_ID_CAP];
    char     thread[LILA_CONV_THREAD_CAP];
    char     session[LILA_CONV_SESSION_CAP];
    char     role[LILA_CONV_ROLE_CAP];       /* user, assistant, tool, system, summary */
    char     project[LILA_CONV_META_CAP];
    char     topic[LILA_CONV_META_CAP];
    char     tool[LILA_CONV_TOOL_CAP];
    char     target[LILA_CONV_TARGET_CAP];
    char     status[LILA_CONV_STATUS_CAP];
    uint64_t ts_ms;
    char     content[LILA_CONV_CONTENT_CAP];
} LilaConvEvent;

typedef struct LilaConvStore LilaConvStore;

LilaConvStore *lila_conv_open(const char *root_dir, char *err, size_t err_cap);
void           lila_conv_close(LilaConvStore *s);
const char    *lila_conv_root(const LilaConvStore *s);
int            lila_conv_count(const LilaConvStore *s);
int            lila_conv_reload(LilaConvStore *s);

/* Append one immutable event to memory and the persistent JSONL log.
 * Returns event id length or <0 on failure. */
int lila_conv_append(LilaConvStore *s, const char *thread, const char *session,
                     const char *role, const char *content,
                     const char *project, const char *topic,
                     const char *tool, const char *target, const char *status,
                     uint64_t ts_ms, char out_id[LILA_CONV_EVENT_ID_CAP]);

/* Bounded context for a thread: recent thread events (working context) plus
 * relevant events recalled from other threads by keyword overlap. */
int lila_conv_reconstruct_context(const LilaConvStore *s, const char *thread,
                                  const char *query, int max_tokens,
                                  char *out, size_t out_cap);

/* Cross-thread related recall only (no active-thread dump). Used when the
 * active thread's turns are already seeded into the model context. */
int lila_conv_related_context(const LilaConvStore *s, const char *thread,
                              const char *query, int max_tokens,
                              char *out, size_t out_cap);

/* Event accessors for rebuilding a provider context window from the log. */
int lila_conv_event_count(const LilaConvStore *s);
const LilaConvEvent *lila_conv_event_at(const LilaConvStore *s, int idx);

/* JSON helpers */
int lila_conv_threads_json(const LilaConvStore *s, char *out, size_t out_cap);
int lila_conv_events_json(const LilaConvStore *s, const char *thread, int limit,
                          char *out, size_t out_cap);

/* UI-facing history for a thread: {"count":N,"turns":[{"role":"user"|"assistant","text":"..."}]} */
int lila_conv_history_json(const LilaConvStore *s, const char *thread, int max_turns,
                           char *out, size_t out_cap);

/* Heuristic memory extraction candidates (decision / preference / task / fact)
 * from recent events of a thread. Raw events remain untouched. JSON array out. */
int lila_conv_extract_candidates(const LilaConvStore *s, const char *thread, int max_out,
                                 char *out, size_t out_cap);

/* Cross-thread event search: keyword overlap over user/assistant/summary events.
 * exclude_thread may be NULL. Returns JSON {"query":..,"results":[{event_id,thread_id,role,topic,ts_ms,snippet,score}]}. */
int lila_conv_search_json(const LilaConvStore *s, const char *query, const char *exclude_thread,
                          int max_results, char *out, size_t out_cap);

typedef struct {
    char     id[LILA_CONV_META_CAP];
    char     title[LILA_CONV_TARGET_CAP];
    char     kind[16];     /* "chat" | "task" */
    char     status[LILA_CONV_STATUS_CAP];
    char     summary[192];
    uint64_t last_ts_ms;
    int      turn_count;
} LilaConvChunk;

int lila_conv_list_chunks(const LilaConvStore *s, const char *thread,
                          LilaConvChunk *out, int max_out);
int lila_conv_chunks_json(const LilaConvStore *s, const char *thread,
                          char *out, size_t out_cap);
int lila_conv_upsert_chunk_summary(LilaConvStore *s, const char *thread, const char *session,
                                   const char *chunk_id, const char *title,
                                   const char *kind, const char *status, const char *summary);

#ifdef __cplusplus
}
#endif

#endif /* LILA_CONVERSATION_H */
