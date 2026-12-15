#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define FILE_SIZE_BYTES (512ULL * 1024ULL * 1024ULL)
#define TILE_SIZE_BYTES (256ULL * 1024ULL)
#define NUM_TILES       (FILE_SIZE_BYTES / TILE_SIZE_BYTES)
#define MAX_QD          32
#define Q4_REPACK_BLK   34

typedef struct {
    int8_t qs[64];
    float  d;
    float  bias;
    uint8_t _pad[24];
} Q8_64Block;

typedef struct {
    volatile int stop_flag;
    const uint8_t *w_buf;
    const Q8_64Block *qx;
    int n_rows;
    int n_blk;
    uint64_t iters;
} ComputeCtx;

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline void q4_repack_dot2_avx2(const uint8_t *r0, const uint8_t *r1,
                                         const Q8_64Block *qx, int n_blk,
                                         float *out0, float *out1) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk0 = r0 + (size_t)b * Q4_REPACK_BLK;
        const uint8_t *blk1 = r1 + (size_t)b * Q4_REPACK_BLK;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk0, 2);
        memcpy(&d1_raw, blk1, 2);
        float sw0 = _cvtsh_ss(d0_raw);
        float sw1 = _cvtsh_ss(d1_raw);

        const Q8_64Block *xb = &qx[b];
        __m256i x_lo = _mm256_load_si256((const __m256i *)(xb->qs + 0));
        __m256i x_hi = _mm256_load_si256((const __m256i *)(xb->qs + 32));
        __m256i wb0  = _mm256_loadu_si256((const __m256i *)(blk0 + 2));
        __m256i wb1  = _mm256_loadu_si256((const __m256i *)(blk1 + 2));

        __m256i p0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
        __m256i p1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));

        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw0 * xb->d), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw1 * xb->d), a1);
        b0 += sw0 * xb->bias;
        b1 += sw1 * xb->bias;
    }
    *out0 = hsum_ps_avx2(a0) + b0;
    *out1 = hsum_ps_avx2(a1) + b1;
}

static void *compute_worker(void *arg) {
    ComputeCtx *ctx = (ComputeCtx *)arg;
    size_t row_bytes = (size_t)ctx->n_blk * Q4_REPACK_BLK;
    double acc = 0.0;
    uint64_t iters = 0;

    while (!__atomic_load_n(&ctx->stop_flag, __ATOMIC_RELAXED)) {
        for (int i = 0; i + 1 < ctx->n_rows; i += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            const uint8_t *r0 = ctx->w_buf + (size_t)i * row_bytes;
            q4_repack_dot2_avx2(r0, r0 + row_bytes, ctx->qx, ctx->n_blk, &v0, &v1);
            acc += (double)(v0 + v1);
        }
        iters++;
    }
    ctx->iters = iters + (uint64_t)(acc * 0.0);
    return NULL;
}

typedef struct {
    int fd;
    int qd;
    uint64_t next_tile;
    pthread_mutex_t mu;
} IoPool;

typedef struct {
    IoPool *pool;
    uint8_t *buf;
} IoWorkerArg;

static void *io_worker(void *arg) {
    IoWorkerArg *wa = (IoWorkerArg *)arg;
    IoPool *p = wa->pool;
    for (;;) {
        uint64_t t = __atomic_fetch_add(&p->next_tile, 1, __ATOMIC_RELAXED);
        if (t >= NUM_TILES) break;
        off_t off = (off_t)(t * TILE_SIZE_BYTES);
        size_t done = 0;
        while (done < TILE_SIZE_BYTES) {
            ssize_t r = pread(p->fd, wa->buf + done, TILE_SIZE_BYTES - done, off + (off_t)done);
            if (r <= 0) break;
            done += (size_t)r;
        }
    }
    return NULL;
}

static double run_odirect_bench(int fd, int qd, uint8_t **bufs, double *out_dt) {
    posix_fadvise(fd, 0, FILE_SIZE_BYTES, POSIX_FADV_DONTNEED);

    IoPool pool = { .fd = fd, .qd = qd, .next_tile = 0 };
    pthread_t th[MAX_QD];
    IoWorkerArg args[MAX_QD];

    double t0 = now_sec();
    for (int i = 0; i < qd; ++i) {
        args[i].pool = &pool;
        args[i].buf = bufs[i];
        pthread_create(&th[i], NULL, io_worker, &args[i]);
    }
    for (int i = 0; i < qd; ++i) {
        pthread_join(th[i], NULL);
    }
    double t1 = now_sec();
    double dt = t1 - t0;
    *out_dt = dt;
    return ((double)FILE_SIZE_BYTES / (1024.0 * 1024.0)) / dt;
}

int main(void) {
    const char *path = "/tmp/exp_t2_wsl_512m.bin";
    int wfd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (wfd < 0) { perror("open write"); return 1; }

    size_t chunk_sz = 4ULL * 1024ULL * 1024ULL;
    uint8_t *wchunk = aligned_alloc(4096, chunk_sz);
    for (size_t i = 0; i < chunk_sz; i += 4) {
        uint32_t v = (uint32_t)(i * 2654435761u ^ 0xA5A55A5Au);
        memcpy(wchunk + i, &v, 4);
    }
    for (size_t c = 0; c < FILE_SIZE_BYTES / chunk_sz; ++c) {
        if (write(wfd, wchunk, chunk_sz) != (ssize_t)chunk_sz) { perror("write"); return 1; }
    }
    fsync(wfd);
    posix_fadvise(wfd, 0, FILE_SIZE_BYTES, POSIX_FADV_DONTNEED);
    close(wfd);
    free(wchunk);

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); unlink(path); return 1; }

    uint8_t *bufs[MAX_QD];
    for (int i = 0; i < MAX_QD; ++i) bufs[i] = aligned_alloc(4096, TILE_SIZE_BYTES);

    const int n_blk = 80, n_rows = 1024;
    size_t w_bytes = (size_t)n_rows * (size_t)n_blk * Q4_REPACK_BLK;
    uint8_t *w_buf = aligned_alloc(4096, w_bytes);
    Q8_64Block *qx = aligned_alloc(32, (size_t)n_blk * sizeof(Q8_64Block));
    for (size_t i = 0; i < w_bytes; ++i) w_buf[i] = (uint8_t)(i * 17u + 3u);
    for (int b = 0; b < n_blk; ++b) {
        uint16_t one_fp16 = 0x3C00;
        for (int r = 0; r < n_rows; ++r) memcpy(w_buf + ((size_t)r * n_blk + b) * Q4_REPACK_BLK, &one_fp16, 2);
        for (int k = 0; k < 64; ++k) qx[b].qs[k] = (int8_t)((k % 13) - 6);
        qx[b].d = 0.01f;
        qx[b].bias = -0.1f;
    }

    const int qds[] = {1, 4, 8, 16, 32};
    printf("Exp T2 Part A (WSL2 O_DIRECT ext4.vhdx Baseline)\n");
    printf("\n--- IDLE (Sequential 256 KiB O_DIRECT) ---\n");
    printf("%-4s  %-12s  %-10s\n", "QD", "MB/s", "Elapsed(s)");
    for (int i = 0; i < 5; ++i) {
        double dt = 0.0;
        double mbs = run_odirect_bench(fd, qds[i], bufs, &dt);
        printf("%-4d  %-12.2f  %-10.4f\n", qds[i], mbs, dt);
        fflush(stdout);
    }

    printf("\n--- CONCURRENT AVX2 Q4_REPACK COMPUTE + O_DIRECT ---\n");
    printf("%-4s  %-12s  %-10s  %-12s\n", "QD", "MB/s", "Elapsed(s)", "ComputeIters");
    for (int i = 0; i < 5; ++i) {
        ComputeCtx ctx = { .stop_flag = 0, .w_buf = w_buf, .qx = qx, .n_rows = n_rows, .n_blk = n_blk };
        pthread_t cth;
        pthread_create(&cth, NULL, compute_worker, &ctx);
        double dt = 0.0;
        double mbs = run_odirect_bench(fd, qds[i], bufs, &dt);
        __atomic_store_n(&ctx.stop_flag, 1, __ATOMIC_RELAXED);
        pthread_join(cth, NULL);
        printf("%-4d  %-12.2f  %-10.4f  %-12llu\n", qds[i], mbs, dt, (unsigned long long)ctx.iters);
        fflush(stdout);
    }

    free(w_buf);
    free(qx);
    for (int i = 0; i < MAX_QD; ++i) free(bufs[i]);
    close(fd);
    unlink(path);
    printf("\nCleaned up %s successfully.\n", path);
    return 0;
}
