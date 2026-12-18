/*
 * lila_duplex.h — Full-Duplex TCP Loopback RPC & Live Frame Server
 */

#ifndef LILA_DUPLEX_H
#define LILA_DUPLEX_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaDuplexServer LilaDuplexServer;
typedef void (*LilaDuplexFrameCb)(const char *b64_jpeg, const char *evidence, void *ctx);

LilaDuplexServer *lila_duplex_start(uint16_t port, const char *api_token,
                                    LilaDuplexFrameCb on_frame, void *frame_ctx);
void lila_duplex_stop(LilaDuplexServer *srv);
int  lila_duplex_is_connected(LilaDuplexServer *srv);
int  lila_duplex_rpc(LilaDuplexServer *srv, uint64_t seq, const char *kind,
                     const char *tool, const char *payload, int timeout_ms,
                     int *out_ok, char *out_ev, size_t ev_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_DUPLEX_H */
