#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "llama.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *model_path = argv[1];
    int use_mmap = 1;
    int cold = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--no-mmap") == 0) use_mmap = 0;
        else if (strcmp(argv[i], "--mmap") == 0) use_mmap = 1;
        else if (strcmp(argv[i], "--cold") == 0) cold = 1;
    }

    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    if (cold) {
        int fd = open(model_path, O_RDONLY);
        if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); close(fd); }
    }

    llama_model_params mp = llama_model_default_params();
    double t0 = now_ms();
    llama_model *m = llama_model_load_from_file(model_path, mp);
    double t1 = now_ms();
    if (!m) { fprintf(stderr, "llama_model_load_from_file failed\n"); return 2; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    llama_context *ctx = llama_init_from_model(m, cp);
    double t2 = now_ms();
    if (!ctx) { fprintf(stderr, "llama_init_from_model failed\n"); llama_model_free(m); return 3; }

    printf("LOAD_MS open_ms=%.3f sess_ms=%.3f total_ms=%.3f\n", t1 - t0, t2 - t1, t2 - t0);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
