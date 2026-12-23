/*
 * lila_live.h — Gemini Live Bidirectional WebSocket Client (TLS via dlopen)
 */

#ifndef LILA_LIVE_H
#define LILA_LIVE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaLiveSession LilaLiveSession;
typedef void (*LilaLiveTextCb)(const char *text, int is_thought, void *ctx);

LilaLiveSession *lila_live_connect(const char *api_key, const char *model,
                                   const char *system_prompt,
                                   LilaLiveTextCb on_text, void *cb_ctx,
                                   char *err_buf, size_t err_cap);
int  lila_live_send_text(LilaLiveSession *s, const char *text);
int  lila_live_send_frame(LilaLiveSession *s, const char *jpeg_b64);
int  lila_live_is_connected(LilaLiveSession *s);
int  lila_live_status_json(LilaLiveSession *s, char *out, size_t cap);
void lila_live_close(LilaLiveSession *s);

#ifdef __cplusplus
}
#endif

#endif /* LILA_LIVE_H */
