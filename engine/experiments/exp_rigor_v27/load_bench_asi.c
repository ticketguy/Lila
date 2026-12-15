#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef void *(*OpenFn)(const char *, char *, size_t);
typedef void  (*CloseFn)(void *);
typedef void *(*SessCreateFn)(void *, unsigned, unsigned, char *, size_t);
typedef void  (*SessFreeFn)(void *);

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const char *so_path = argv[1];
    const char *model_path = argv[2];
    int cold = (argc > 3 && strcmp(argv[3], "--cold") == 0);

    void *h = dlopen(so_path, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    OpenFn open_fn = (OpenFn)dlsym(h, "lila_asi_open");
    CloseFn close_fn = (CloseFn)dlsym(h, "lila_asi_close");
    SessCreateFn sc_fn = (SessCreateFn)dlsym(h, "lila_asi_session_create");
    SessFreeFn sf_fn = (SessFreeFn)dlsym(h, "lila_asi_session_free");
    if (!open_fn || !close_fn || !sc_fn || !sf_fn) return 3;

    if (cold) {
        int fd = open(model_path, O_RDONLY);
        if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
    }

    char err[512] = {0};
    double t0 = now_ms();
    void *m = open_fn(model_path, err, sizeof(err));
    double t1 = now_ms();
    if (!m) { fprintf(stderr, "open failed: %s\n", err); return 4; }
    void *s = sc_fn(m, 2048u, 2u, err, sizeof(err));
    double t2 = now_ms();
    if (!s) { fprintf(stderr, "sess failed: %s\n", err); close_fn(m); return 5; }
    printf("LOAD_MS open_ms=%.3f sess_ms=%.3f total_ms=%.3f\n", t1 - t0, t2 - t1, t2 - t0);
    sf_fn(s);
    close_fn(m);
    dlclose(h);
    return 0;
}
