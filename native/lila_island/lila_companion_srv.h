#ifndef LILA_COMPANION_SRV_H
#define LILA_COMPANION_SRV_H

#include <stddef.h>

/*
 * Callback provided by lila_island_win32.c (`lila_http_json`) to forward
 * authenticated phone companion calls to the local mTLS daemon (127.0.0.1:8765).
 */
typedef int (*LilaCompanionDaemonFn)(const char *method,
                                     const char *path,
                                     const char *body,
                                     char *resp,
                                     size_t resp_cap);

int  lila_companion_srv_start(LilaCompanionDaemonFn daemon_fn);
void lila_companion_srv_stop(void);
void lila_companion_get_url(char *out, size_t cap);
void lila_companion_get_masked_url(char *out, size_t cap);
void lila_companion_rotate_token(void);
void lila_companion_cycle_ip(void);
int  lila_companion_ip_count(void);
void lila_companion_get_active_medium(char *out, size_t cap);
void lila_companion_push_cmd(const char *cmd, const char *text);
void lila_companion_set_theme(const char *mode, const char *palette);
void lila_companion_set_chat_sync_cb(void (*cb)(const char *user_msg, const char *ai_reply));
int  lila_companion_share_file(const char *full_path, char *out_name, size_t name_cap);

#endif /* LILA_COMPANION_SRV_H */
