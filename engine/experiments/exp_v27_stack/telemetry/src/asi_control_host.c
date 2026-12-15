#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_control.h"
#include "asi_telemetry.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

typedef struct {
    AsiTelBus    *bus;
    int           tel_fd;
    int           tel_listen_fd;
    _Atomic int   tel_client_fd;
    _Atomic int   stop;
    int           outerflow_format;
    char          default_08b[512];
    char          default_27b[512];
    uint64_t      last_reported_ring_drops;
    uint64_t      wire_drops;
} TelPumpCtx;

static int create_unix_listener(const char *path)
{
    if (!path || strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) return -1;
    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 4) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int write_nonblock_all(int fd, const char *buf, size_t len)
{
    size_t off = 0u;
    int retries = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w < 0) {
            if (errno == ENOTSOCK) {
                w = write(fd, buf + off, len - off);
            }
            if (w < 0) {
                if ((errno == EAGAIN || errno == EWOULDBLOCK) && retries < 2) {
                    retries++;
                    struct timespec ts = { 0, 100000 };
                    nanosleep(&ts, NULL);
                    continue;
                }
                return -1;
            }
        }
        off += (size_t)w;
    }
    return 0;
}

static void send_outerflow_handshake_to_fd(const TelPumpCtx *ctx, int fd)
{
    if (!ctx || !ctx->outerflow_format || fd < 0) return;
    char hs[8192];
    int n = asi_tel_build_outerflow_handshake(NULL, ctx->default_08b, ctx->default_27b, hs, sizeof(hs));
    if (n > 0) write_nonblock_all(fd, hs, (size_t)n);
}

static void *tel_pump_thread(void *arg)
{
    TelPumpCtx *ctx = (TelPumpCtx *)arg;
    char line[8192];
    AsiTelEvent ev;

    if (ctx->tel_listen_fd < 0 && ctx->tel_fd >= 0 && ctx->outerflow_format) {
        send_outerflow_handshake_to_fd(ctx, ctx->tel_fd);
    }

    while (!atomic_load_explicit(&ctx->stop, memory_order_relaxed)) {
        if (ctx->tel_listen_fd >= 0) {
            struct pollfd pfd = { ctx->tel_listen_fd, POLLIN, 0 };
            if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
                int cfd = accept(ctx->tel_listen_fd, NULL, NULL);
                if (cfd >= 0) {
                    int flags = fcntl(cfd, F_GETFL, 0);
                    if (flags >= 0) fcntl(cfd, F_SETFL, flags | O_NONBLOCK);
                    int old = atomic_exchange(&ctx->tel_client_fd, cfd);
                    if (old >= 0) close(old);
                    send_outerflow_handshake_to_fd(ctx, cfd);
                }
            }
        }

        int drained = 0;
        AsiTelBusStats cur_st;
        asi_tel_stats(ctx->bus, &cur_st);
        while (asi_tel_poll(ctx->bus, &ev) == 1) {
            drained++;
            int n = ctx->outerflow_format
                ? asi_tel_event_to_outerflow_ndjson(&ev, cur_st.dropped, line, sizeof(line))
                : asi_tel_event_to_ndjson(&ev, line, sizeof(line));
            if (n <= 0) continue;
            int cfd = atomic_load(&ctx->tel_client_fd);
            int target_fd = (ctx->tel_listen_fd >= 0) ? cfd : ctx->tel_fd;
            if (target_fd >= 0) {
                if (write_nonblock_all(target_fd, line, (size_t)n) != 0) {
                    ctx->wire_drops++;
                    if (ctx->tel_listen_fd >= 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
                        int old = atomic_exchange(&ctx->tel_client_fd, -1);
                        if (old >= 0) close(old);
                    }
                }
            }
        }

        AsiTelBusStats st;
        asi_tel_stats(ctx->bus, &st);
        if (st.dropped > ctx->last_reported_ring_drops) {
            uint64_t delta = st.dropped - ctx->last_reported_ring_drops;
            ctx->last_reported_ring_drops = st.dropped;
            int target_fd = (ctx->tel_listen_fd >= 0) ? atomic_load(&ctx->tel_client_fd) : ctx->tel_fd;
            if (target_fd >= 0) {
                int n = snprintf(line, sizeof(line),
                                 "{\"schema_version\":\"%s\",\"event_type\":\"DROPPED_SUMMARY\","
                                 "\"ring_dropped_total\":%llu,\"ring_dropped_delta\":%llu,"
                                 "\"wire_drops\":%llu}\n",
                                 ASI_TEL_SCHEMA_VERSION,
                                 (unsigned long long)st.dropped,
                                 (unsigned long long)delta,
                                 (unsigned long long)ctx->wire_drops);
                if (n > 0) write_nonblock_all(target_fd, line, (size_t)n);
            }
        }

        if (drained == 0) {
            struct timespec ts = { 0, 2000000 }; /* 2 ms */
            nanosleep(&ts, NULL);
        }
    }

    /* Final drain on shutdown */
    AsiTelBusStats end_st;
    asi_tel_stats(ctx->bus, &end_st);
    while (asi_tel_poll(ctx->bus, &ev) == 1) {
        int n = ctx->outerflow_format
            ? asi_tel_event_to_outerflow_ndjson(&ev, end_st.dropped, line, sizeof(line))
            : asi_tel_event_to_ndjson(&ev, line, sizeof(line));
        int target_fd = (ctx->tel_listen_fd >= 0) ? atomic_load(&ctx->tel_client_fd) : ctx->tel_fd;
        if (n > 0 && target_fd >= 0) write_nonblock_all(target_fd, line, (size_t)n);
    }
    return NULL;
}

static void handle_control_stream(AsiControlEngine *eng, int in_fd, int out_fd)
{
    FILE *fin = fdopen(dup(in_fd), "r");
    if (!fin) return;
    char *req = (char *)malloc(16384u);
    char *resp = (char *)malloc(65536u);
    if (!req || !resp) {
        free(req);
        free(resp);
        fclose(fin);
        return;
    }

    while (!asi_ctrl_should_shutdown(eng) && fgets(req, 16384, fin) != NULL) {
        size_t rlen = strlen(req);
        while (rlen > 0u && (req[rlen - 1u] == '\n' || req[rlen - 1u] == '\r')) req[--rlen] = '\0';
        if (rlen == 0u) continue;
        asi_ctrl_exec_json(eng, req, resp, 65536u);
        size_t wlen = strlen(resp);
        size_t off = 0u;
        while (off < wlen) {
            ssize_t w = write(out_fd, resp + off, wlen - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
    }

    free(req);
    free(resp);
    fclose(fin);
}

static int fd_is_open(int fd)
{
    return fcntl(fd, F_GETFD) != -1 || errno != EBADF;
}

int main(int argc, char **argv)
{
    signal(SIGPIPE, SIG_IGN);

    const char *ctrl_sock = NULL;
    const char *tel_sock = NULL;
    const char *preload_model = NULL;
    int tel_fd = -1;
    int outerflow_format = 0;
    const char *roots[16];
    uint32_t n_roots = 0u;
    AsiTelLevel init_lvl = ASI_TEL_LIGHT;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--control-sock") == 0 && i + 1 < argc) ctrl_sock = argv[++i];
        else if (strcmp(argv[i], "--telemetry-sock") == 0 && i + 1 < argc) tel_sock = argv[++i];
        else if (strcmp(argv[i], "--telemetry-fd") == 0 && i + 1 < argc) tel_fd = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model-root") == 0 && i + 1 < argc && n_roots < 16u) roots[n_roots++] = argv[++i];
        else if (strcmp(argv[i], "--preload-model") == 0 && i + 1 < argc) preload_model = argv[++i];
        else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *fmt = argv[++i];
            if (strcmp(fmt, "outerflow") == 0) outerflow_format = 1;
        }
        else if (strcmp(argv[i], "--level") == 0 && i + 1 < argc) {
            const char *ls = argv[++i];
            if (strcmp(ls, "OFF") == 0) init_lvl = ASI_TEL_OFF;
            else if (strcmp(ls, "LIGHT") == 0) init_lvl = ASI_TEL_LIGHT;
            else if (strcmp(ls, "DETAILED") == 0) init_lvl = ASI_TEL_DETAILED;
            else if (strcmp(ls, "DIAGNOSTIC") == 0) init_lvl = ASI_TEL_DIAGNOSTIC;
        }
    }

    AsiTelBus *bus = asi_tel_bus_create(8192u, init_lvl, asi_tel_default_mask_for_level(init_lvl));
    if (!bus) return 1;

    AsiControlConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.allowed_model_roots = n_roots ? roots : NULL;
    cfg.n_model_roots = n_roots;
    cfg.default_max_ctx = 2048u;
    cfg.default_n_threads = 2u;

    AsiControlEngine *eng = asi_ctrl_create(&cfg);
    if (!eng) {
        asi_tel_bus_destroy(bus);
        return 1;
    }
    asi_ctrl_set_telemetry_bus(eng, bus);

    TelPumpCtx pump;
    memset(&pump, 0, sizeof(pump));
    pump.bus = bus;
    pump.tel_listen_fd = -1;
    pump.outerflow_format = outerflow_format;
    if (n_roots > 0u) {
        snprintf(pump.default_08b, sizeof(pump.default_08b), "%s/qwen35_08b_v27_vm.asi", roots[0]);
        snprintf(pump.default_27b, sizeof(pump.default_27b), "%s/qwen38_27b_v27_r4.asi", roots[0]);
    }
    atomic_init(&pump.tel_client_fd, -1);
    atomic_init(&pump.stop, 0);

    if (preload_model && preload_model[0]) {
        char req[1024], resp[2048];
        snprintf(req, sizeof(req), "{\"id\":\"preload-m\",\"cmd\":\"load_model\",\"path\":\"%s\"}", preload_model);
        if (asi_ctrl_exec_json(eng, req, resp, sizeof(resp)) == 0) {
            snprintf(req, sizeof(req), "{\"id\":\"preload-s\",\"cmd\":\"create_session\",\"max_ctx\":2048,\"n_threads\":2}");
            asi_ctrl_exec_json(eng, req, resp, sizeof(resp));
        } else {
            fprintf(stderr, "[asi-control-host] preload warning: %s", resp);
        }
    }

    if (tel_sock) {
        pump.tel_listen_fd = create_unix_listener(tel_sock);
        if (pump.tel_listen_fd < 0) {
            fprintf(stderr, "Failed to bind telemetry socket %s\n", tel_sock);
            asi_ctrl_destroy(eng);
            asi_tel_bus_destroy(bus);
            return 1;
        }
    } else if (tel_fd >= 0) {
        pump.tel_fd = tel_fd;
    } else {
        pump.tel_fd = fd_is_open(3) ? 3 : STDERR_FILENO;
    }

    pthread_t pth;
    pthread_create(&pth, NULL, tel_pump_thread, &pump);

    if (ctrl_sock) {
        int c_listen = create_unix_listener(ctrl_sock);
        if (c_listen < 0) {
            fprintf(stderr, "Failed to bind control socket %s\n", ctrl_sock);
            atomic_store(&pump.stop, 1);
            pthread_join(pth, NULL);
            if (pump.tel_listen_fd >= 0) close(pump.tel_listen_fd);
            asi_ctrl_destroy(eng);
            asi_tel_bus_destroy(bus);
            return 1;
        }
        while (!asi_ctrl_should_shutdown(eng)) {
            int cfd = accept(c_listen, NULL, NULL);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            handle_control_stream(eng, cfd, cfd);
            close(cfd);
        }
        close(c_listen);
        unlink(ctrl_sock);
    } else {
        handle_control_stream(eng, STDIN_FILENO, STDOUT_FILENO);
    }

    atomic_store(&pump.stop, 1);
    pthread_join(pth, NULL);

    int old_cfd = atomic_exchange(&pump.tel_client_fd, -1);
    if (old_cfd >= 0) close(old_cfd);
    if (pump.tel_listen_fd >= 0) {
        close(pump.tel_listen_fd);
        if (tel_sock) unlink(tel_sock);
    }
    asi_ctrl_destroy(eng);
    asi_tel_bus_destroy(bus);
    return 0;
}
