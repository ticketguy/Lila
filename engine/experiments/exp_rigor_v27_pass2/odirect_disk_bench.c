#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t read_sdd_sectors(void) {
    FILE *f = fopen("/sys/block/sdd/stat", "r");
    if (!f) return 0;
    unsigned long long r_ios, r_mrg, r_sec;
    int n = fscanf(f, "%llu %llu %llu", &r_ios, &r_mrg, &r_sec);
    fclose(f);
    return (n == 3) ? (uint64_t)r_sec : 0;
}

typedef struct {
    int fd;
    size_t bs;
    uint64_t total_bytes;
    _Atomic uint64_t next_off;
    uint8_t *buf;
} IoCtx;

static void *io_worker(void *arg) {
    IoCtx *ctx = (IoCtx *)arg;
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 4096, ctx->bs) != 0) return NULL;
    for (;;) {
        uint64_t off = __atomic_fetch_add(&ctx->next_off, ctx->bs, __ATOMIC_RELAXED);
        if (off >= ctx->total_bytes) break;
        size_t want = ctx->bs;
        if (off + want > ctx->total_bytes) want = (size_t)(ctx->total_bytes - off);
        want = (want / 4096u) * 4096u;
        if (want == 0) break;
        ssize_t got = pread(ctx->fd, buf, want, (off_t)off);
        if (got <= 0) break;
    }
    free(buf);
    return NULL;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    const char *path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    uint64_t scan_bytes = 4ull * 1024ull * 1024ull * 1024ull; /* 4 GiB per trial */
    if (argc > 1) path = argv[1];
    if (argc > 2) scan_bytes = (uint64_t)atoll(argv[2]) * 1024ull * 1024ull;

    int fd_cold = open(path, O_RDONLY);
    if (fd_cold >= 0) { posix_fadvise(fd_cold, 0, 0, POSIX_FADV_DONTNEED); close(fd_cold); }

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }

    const size_t bss[3] = {256u * 1024u, 1024u * 1024u, 4096u * 1024u};
    const int qds[3] = {1, 4, 8};

    printf("=== Task 6: O_DIRECT Sequential Read Ceiling (scan=%.2f GiB, WSL ext4) ===\n",
           (double)scan_bytes / (1024.0 * 1024.0 * 1024.0));
    for (int bi = 0; bi < 3; ++bi) {
        for (int qi = 0; qi < 3; ++qi) {
            size_t bs = bss[bi];
            int qd = qds[qi];
            double reps[3];
            uint64_t sdd_mb_last = 0;
            for (int r = 0; r < 3; ++r) {
                IoCtx ctx = {fd, bs, scan_bytes, 0, NULL};
                pthread_t th[8];
                uint64_t s0 = read_sdd_sectors();
                double t0 = now_s();
                for (int t = 0; t < qd; ++t) pthread_create(&th[t], NULL, io_worker, &ctx);
                for (int t = 0; t < qd; ++t) pthread_join(th[t], NULL);
                double dt = now_s() - t0;
                uint64_t s1 = read_sdd_sectors();
                reps[r] = ((double)scan_bytes / 1e6) / dt;
                sdd_mb_last = (s1 - s0) * 512ull / 1000000ull;
            }
            qsort(reps, 3, sizeof(double), cmp_double);
            double med = reps[1];
            double spread = reps[2] - reps[0];
            printf("bs=%4zu KiB | qd=%d | med=%6.1f MB/s (spread=%.1f, all=[%.1f, %.1f, %.1f]) | sdd_last=%llu MB\n",
                   bs / 1024u, qd, med, spread, reps[0], reps[1], reps[2], (unsigned long long)sdd_mb_last);
            fflush(stdout);
        }
    }
    close(fd);
    return 0;
}
