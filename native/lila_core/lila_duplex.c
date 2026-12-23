/*
 * lila_duplex.c — Pure-C11 TCP Loopback Full-Duplex RPC & Frame Server
 */

#include "lila_duplex.h"
#include "../lila_hal.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define DUPLEX_MAX_SLOTS 16
#define DUPLEX_LINE_CAP  (1536u * 1024u)
#define DUPLEX_EV_CAP    4096u

typedef struct {
    int            in_use;
    int            done;
    int            aborted;
    uint64_t       seq;
    int            ok;
    char           ev[DUPLEX_EV_CAP];
    pthread_cond_t cond;
} DuplexRpcSlot;

struct LilaDuplexServer {
    int               listen_fd;
    int               client_fd;
    int               wake_pipe[2];
    int               stop_flag;
    char             *api_token;
    LilaDuplexFrameCb on_frame;
    void             *frame_ctx;

    pthread_t         thread;
    int               thread_started;
    pthread_mutex_t   mu;
    pthread_mutex_t   send_mu;

    DuplexRpcSlot     slots[DUPLEX_MAX_SLOTS];
    char             *line_buf;
    size_t            line_len;
    int               line_discard;
};

static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void set_tcp_nodelay(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static void abort_all_slots_locked(LilaDuplexServer *srv) {
    for (int i = 0; i < DUPLEX_MAX_SLOTS; ++i) {
        if (srv->slots[i].in_use && !srv->slots[i].done) {
            srv->slots[i].aborted = 1;
            pthread_cond_signal(&srv->slots[i].cond);
        }
    }
}

static int verify_auth_line(const char *line, const char *expected_token) {
    if (strncmp(line, "AUTH", 4) != 0) return 0;
    if (!expected_token || !expected_token[0]) {
        return (line[4] == '\0' || line[4] == ' ');
    }
    if (line[4] != ' ') return 0;
    const char *tok = line + 5;
    size_t tlen = strlen(tok);
    size_t elen = strlen(expected_token);
    if (tlen != elen) return 0;
    return lila_ct_equal((const uint8_t *)tok, (const uint8_t *)expected_token, elen);
}

static int read_auth_line(int fd, char *buf, size_t cap) {
    struct timeval tv;
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    size_t pos = 0;
    while (pos + 1 < cap) {
        char c = 0;
        ssize_t n = recv(fd, &c, 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        if (c == '\n') {
            while (pos > 0 && buf[pos - 1] == '\r') pos--;
            buf[pos] = '\0';
            return 0;
        }
        buf[pos++] = c;
    }
    return -1;
}

static void handle_client_line(LilaDuplexServer *srv, const char *line) {
    if (strncmp(line, "ACK ", 4) == 0) {
        const char *p = line + 4;
        char *endptr = NULL;
        errno = 0;
        unsigned long long seq_val = strtoull(p, &endptr, 10);
        if (errno != 0 || endptr == p || *endptr != '\t') return;

        p = endptr + 1;
        int ok = (*p == '1') ? 1 : 0;
        const char *tab2 = strchr(p, '\t');
        const char *ev = tab2 ? (tab2 + 1) : "";

        pthread_mutex_lock(&srv->mu);
        for (int i = 0; i < DUPLEX_MAX_SLOTS; ++i) {
            DuplexRpcSlot *slot = &srv->slots[i];
            if (slot->in_use && !slot->done && slot->seq == (uint64_t)seq_val) {
                slot->ok = ok;
                snprintf(slot->ev, sizeof(slot->ev), "%s", ev);
                slot->done = 1;
                pthread_cond_signal(&slot->cond);
                break;
            }
        }
        pthread_mutex_unlock(&srv->mu);
    } else if (strncmp(line, "FRAME ", 6) == 0) {
        if (srv->on_frame) {
            srv->on_frame(line + 6, "duplex_frame", srv->frame_ctx);
        }
    }
}

static void process_client_bytes(LilaDuplexServer *srv, const char *data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        char c = data[i];
        if (c == '\n') {
            if (!srv->line_discard) {
                size_t len = srv->line_len;
                while (len > 0 && srv->line_buf[len - 1] == '\r') len--;
                srv->line_buf[len] = '\0';
                handle_client_line(srv, srv->line_buf);
            }
            srv->line_len = 0;
            srv->line_discard = 0;
        } else if (!srv->line_discard) {
            if (srv->line_len + 1 < DUPLEX_LINE_CAP) {
                srv->line_buf[srv->line_len++] = c;
            } else {
                srv->line_discard = 1;
            }
        }
    }
}

static void *duplex_worker(void *arg) {
    LilaDuplexServer *srv = (LilaDuplexServer *)arg;
    char *rx_chunk = (char *)malloc(65536);
    if (!rx_chunk) return NULL;

    for (;;) {
        pthread_mutex_lock(&srv->mu);
        int stop = srv->stop_flag;
        int cli_fd = srv->client_fd;
        pthread_mutex_unlock(&srv->mu);

        if (stop) break;

        struct pollfd pfd[3];
        nfds_t nfds = 0;

        pfd[nfds].fd = srv->wake_pipe[0];
        pfd[nfds].events = POLLIN;
        pfd[nfds].revents = 0;
        nfds++;

        pfd[nfds].fd = srv->listen_fd;
        pfd[nfds].events = POLLIN;
        pfd[nfds].revents = 0;
        nfds++;

        int cli_idx = -1;
        if (cli_fd >= 0) {
            cli_idx = (int)nfds;
            pfd[nfds].fd = cli_fd;
            pfd[nfds].events = POLLIN;
            pfd[nfds].revents = 0;
            nfds++;
        }

        int rc = poll(pfd, nfds, 200);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }

        if (pfd[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            char drain[64];
            ssize_t dr = read(srv->wake_pipe[0], drain, sizeof(drain));
            (void)dr;
            pthread_mutex_lock(&srv->mu);
            stop = srv->stop_flag;
            pthread_mutex_unlock(&srv->mu);
            if (stop) break;
        }

        if (pfd[1].revents & POLLIN) {
            int new_fd = accept(srv->listen_fd, NULL, NULL);
            if (new_fd >= 0) {
                set_tcp_nodelay(new_fd);
                char auth_buf[4096];
                if (read_auth_line(new_fd, auth_buf, sizeof(auth_buf)) == 0 &&
                    verify_auth_line(auth_buf, srv->api_token) &&
                    send_all(new_fd, "OK\n", 3) == 0) {
                    struct timeval tv0 = {0, 0};
                    (void)setsockopt(new_fd, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));

                    pthread_mutex_lock(&srv->mu);
                    int old_fd = srv->client_fd;
                    srv->client_fd = new_fd;
                    abort_all_slots_locked(srv);
                    pthread_mutex_unlock(&srv->mu);

                    if (old_fd >= 0) {
                        pthread_mutex_lock(&srv->send_mu);
                        close(old_fd);
                        pthread_mutex_unlock(&srv->send_mu);
                    }
                    srv->line_len = 0;
                    srv->line_discard = 0;
                } else {
                    close(new_fd);
                }
            }
        }

        if (cli_idx >= 0 && (pfd[cli_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = recv(cli_fd, rx_chunk, 65536, 0);
            if (n > 0) {
                process_client_bytes(srv, rx_chunk, (size_t)n);
            } else if (n == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
                pthread_mutex_lock(&srv->mu);
                if (srv->client_fd == cli_fd) {
                    srv->client_fd = -1;
                    abort_all_slots_locked(srv);
                }
                pthread_mutex_unlock(&srv->mu);
                pthread_mutex_lock(&srv->send_mu);
                close(cli_fd);
                pthread_mutex_unlock(&srv->send_mu);
                srv->line_len = 0;
                srv->line_discard = 0;
            }
        }
    }

    free(rx_chunk);
    return NULL;
}

LilaDuplexServer *lila_duplex_start(uint16_t port, const char *api_token,
                                    LilaDuplexFrameCb on_frame, void *frame_ctx) {
    signal(SIGPIPE, SIG_IGN);

    LilaDuplexServer *srv = (LilaDuplexServer *)calloc(1, sizeof(LilaDuplexServer));
    if (!srv) return NULL;

    srv->listen_fd = -1;
    srv->client_fd = -1;
    srv->wake_pipe[0] = -1;
    srv->wake_pipe[1] = -1;
    srv->on_frame = on_frame;
    srv->frame_ctx = frame_ctx;

    srv->line_buf = (char *)malloc(DUPLEX_LINE_CAP);
    if (!srv->line_buf) {
        free(srv);
        return NULL;
    }

    if (api_token && api_token[0]) {
        size_t len = strlen(api_token);
        srv->api_token = (char *)malloc(len + 1);
        if (!srv->api_token) {
            free(srv->line_buf);
            free(srv);
            return NULL;
        }
        memcpy(srv->api_token, api_token, len + 1);
    }

    pthread_mutex_init(&srv->mu, NULL);
    pthread_mutex_init(&srv->send_mu, NULL);
    for (int i = 0; i < DUPLEX_MAX_SLOTS; ++i) {
        pthread_cond_init(&srv->slots[i].cond, NULL);
    }

    if (pipe(srv->wake_pipe) != 0) {
        lila_duplex_stop(srv);
        return NULL;
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        lila_duplex_stop(srv);
        return NULL;
    }

    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 4) != 0) {
        close(fd);
        lila_duplex_stop(srv);
        return NULL;
    }
    srv->listen_fd = fd;

    if (pthread_create(&srv->thread, NULL, duplex_worker, srv) != 0) {
        lila_duplex_stop(srv);
        return NULL;
    }
    srv->thread_started = 1;
    return srv;
}

void lila_duplex_stop(LilaDuplexServer *srv) {
    if (!srv) return;

    pthread_mutex_lock(&srv->mu);
    srv->stop_flag = 1;
    abort_all_slots_locked(srv);
    pthread_mutex_unlock(&srv->mu);

    if (srv->wake_pipe[1] >= 0) {
        char b = 1;
        ssize_t r = write(srv->wake_pipe[1], &b, 1);
        (void)r;
    }

    if (srv->thread_started) {
        pthread_join(srv->thread, NULL);
        srv->thread_started = 0;
    }

    if (srv->client_fd >= 0) {
        close(srv->client_fd);
        srv->client_fd = -1;
    }
    if (srv->listen_fd >= 0) {
        close(srv->listen_fd);
        srv->listen_fd = -1;
    }
    if (srv->wake_pipe[0] >= 0) close(srv->wake_pipe[0]);
    if (srv->wake_pipe[1] >= 0) close(srv->wake_pipe[1]);

    for (int i = 0; i < DUPLEX_MAX_SLOTS; ++i) {
        pthread_cond_destroy(&srv->slots[i].cond);
    }
    pthread_mutex_destroy(&srv->send_mu);
    pthread_mutex_destroy(&srv->mu);

    if (srv->api_token) {
        lila_secure_zero(srv->api_token, strlen(srv->api_token));
        free(srv->api_token);
    }
    free(srv->line_buf);
    free(srv);
}

int lila_duplex_is_connected(LilaDuplexServer *srv) {
    if (!srv) return 0;
    pthread_mutex_lock(&srv->mu);
    int connected = (srv->client_fd >= 0 && !srv->stop_flag) ? 1 : 0;
    pthread_mutex_unlock(&srv->mu);
    return connected;
}

static void copy_sanitized(char *dst, const char *src, size_t len, int strip_tab) {
    for (size_t i = 0; i < len; ++i) {
        char c = src[i];
        if (c == '\r' || c == '\n' || (strip_tab && c == '\t')) {
            dst[i] = ' ';
        } else {
            dst[i] = c;
        }
    }
}

int lila_duplex_rpc(LilaDuplexServer *srv, uint64_t seq, const char *kind,
                     const char *tool, const char *payload, int timeout_ms,
                     int *out_ok, char *out_ev, size_t ev_cap) {
    if (out_ok) *out_ok = 0;
    if (out_ev && ev_cap > 0) out_ev[0] = '\0';
    if (!srv) return -1;

    const char *k = kind ? kind : "";
    const char *t = tool ? tool : "";
    const char *p = payload ? payload : "";

    size_t klen = strlen(k);
    size_t tlen = strlen(t);
    size_t plen = strlen(p);

    char seq_buf[32];
    int slen = snprintf(seq_buf, sizeof(seq_buf), "CMD %llu\t", (unsigned long long)seq);
    if (slen < 0) return -1;

    size_t total = (size_t)slen + klen + 1 + tlen + 1 + plen + 1;
    char *msg = (char *)malloc(total + 1);
    if (!msg) return -1;

    size_t off = 0;
    memcpy(msg + off, seq_buf, (size_t)slen);
    off += (size_t)slen;
    copy_sanitized(msg + off, k, klen, 1);
    off += klen;
    msg[off++] = '\t';
    copy_sanitized(msg + off, t, tlen, 1);
    off += tlen;
    msg[off++] = '\t';
    copy_sanitized(msg + off, p, plen, 0);
    off += plen;
    msg[off++] = '\n';
    msg[off] = '\0';

    pthread_mutex_lock(&srv->mu);
    if (srv->stop_flag || srv->client_fd < 0) {
        pthread_mutex_unlock(&srv->mu);
        free(msg);
        return -1;
    }

    int slot_idx = -1;
    for (int i = 0; i < DUPLEX_MAX_SLOTS; ++i) {
        if (!srv->slots[i].in_use) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx < 0) {
        pthread_mutex_unlock(&srv->mu);
        free(msg);
        return -1;
    }

    DuplexRpcSlot *slot = &srv->slots[slot_idx];
    slot->in_use = 1;
    slot->done = 0;
    slot->aborted = 0;
    slot->seq = seq;
    slot->ok = 0;
    slot->ev[0] = '\0';
    int fd = srv->client_fd;
    pthread_mutex_unlock(&srv->mu);

    pthread_mutex_lock(&srv->send_mu);
    int send_rc = send_all(fd, msg, off);
    pthread_mutex_unlock(&srv->send_mu);
    free(msg);

    pthread_mutex_lock(&srv->mu);
    if (send_rc != 0) {
        slot->in_use = 0;
        pthread_mutex_unlock(&srv->mu);
        return -1;
    }

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    int eff_timeout = (timeout_ms > 0) ? timeout_ms : 5000;
    ts.tv_sec += eff_timeout / 1000;
    ts.tv_nsec += (long)(eff_timeout % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }

    int timed_out = 0;
    while (!slot->done && !slot->aborted && !srv->stop_flag) {
        int wrc = pthread_cond_timedwait(&slot->cond, &srv->mu, &ts);
        if (wrc == ETIMEDOUT) {
            timed_out = 1;
            break;
        }
    }

    int ok_res = (slot->done && !slot->aborted && !timed_out) ? 0 : -1;
    if (ok_res == 0) {
        if (out_ok) *out_ok = slot->ok;
        if (out_ev && ev_cap > 0) {
            snprintf(out_ev, ev_cap, "%s", slot->ev);
        }
    }
    slot->in_use = 0;
    pthread_mutex_unlock(&srv->mu);

    return ok_res;
}
