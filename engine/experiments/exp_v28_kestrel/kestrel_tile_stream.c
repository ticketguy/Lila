#define _GNU_SOURCE
#include "kestrel_tile_stream.h"

#include <errno.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define KESTREL_ALIGN 4096ULL

static inline double kestrel_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1ULL);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static int pread_exact_odirect(int fd, uint8_t *dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return 0;
}

typedef struct {
    pthread_t thr;
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    int shutdown;

    int has_job;
    int job_done;
    int job_rc;
    int fd;
    uint8_t *dst;
    size_t read_len;
    uint64_t read_off;
    double last_io_ms;
} KestrelIoWorker;

static void *io_worker_main(void *arg) {
    KestrelIoWorker *w = (KestrelIoWorker *)arg;
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->has_job && !w->shutdown) {
            pthread_cond_wait(&w->cv_req, &w->mu);
        }
        if (w->shutdown) break;
        int fd = w->fd;
        uint8_t *dst = w->dst;
        size_t len = w->read_len;
        uint64_t off = w->read_off;
        w->has_job = 0;
        pthread_mutex_unlock(&w->mu);

        double t0 = kestrel_now_ms();
        int rc = pread_exact_odirect(fd, dst, len, off);
        double dt = kestrel_now_ms() - t0;

        pthread_mutex_lock(&w->mu);
        w->job_rc = rc;
        w->last_io_ms += dt;
        w->job_done = 1;
        pthread_cond_signal(&w->cv_done);
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}

KestrelTileStreamer *kestrel_streamer_create(size_t tile_bytes, int n_threads) {
    if (tile_bytes < 64u * 1024u) tile_bytes = 64u * 1024u;
    KestrelTileStreamer *ks = (KestrelTileStreamer *)calloc(1, sizeof(KestrelTileStreamer));
    if (!ks) return NULL;
    ks->tile_bytes = tile_bytes;
    ks->n_threads = (n_threads > 0) ? n_threads : 2;
    /* Extra 8 KiB headroom for 4096-byte O_DIRECT head+tail alignment */
    ks->slot_cap = align_up_sz(tile_bytes + 2u * (size_t)KESTREL_ALIGN, (size_t)KESTREL_ALIGN);
    for (int s = 0; s < 2; ++s) {
        if (posix_memalign((void **)&ks->slot[s], (size_t)KESTREL_ALIGN, ks->slot_cap) != 0) {
            kestrel_streamer_destroy(ks);
            return NULL;
        }
        memset(ks->slot[s], 0, ks->slot_cap);
    }
    KestrelIoWorker *w = (KestrelIoWorker *)calloc(1, sizeof(KestrelIoWorker));
    if (!w) {
        kestrel_streamer_destroy(ks);
        return NULL;
    }
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv_req, NULL);
    pthread_cond_init(&w->cv_done, NULL);
    if (pthread_create(&w->thr, NULL, io_worker_main, w) != 0) {
        free(w);
        kestrel_streamer_destroy(ks);
        return NULL;
    }
    ks->impl = w;
    return ks;
}

void kestrel_streamer_destroy(KestrelTileStreamer *ks) {
    if (!ks) return;
    KestrelIoWorker *w = (KestrelIoWorker *)ks->impl;
    if (w) {
        pthread_mutex_lock(&w->mu);
        w->shutdown = 1;
        pthread_cond_signal(&w->cv_req);
        pthread_mutex_unlock(&w->mu);
        pthread_join(w->thr, NULL);
        pthread_mutex_destroy(&w->mu);
        pthread_cond_destroy(&w->cv_req);
        pthread_cond_destroy(&w->cv_done);
        free(w);
    }
    free(ks->slot[0]);
    free(ks->slot[1]);
    free(ks);
}

static void submit_io_job(KestrelIoWorker *w, int fd, uint8_t *dst, size_t len, uint64_t off) {
    pthread_mutex_lock(&w->mu);
    w->fd = fd;
    w->dst = dst;
    w->read_len = len;
    w->read_off = off;
    w->job_done = 0;
    w->job_rc = 0;
    w->has_job = 1;
    pthread_cond_signal(&w->cv_req);
    pthread_mutex_unlock(&w->mu);
}

static int wait_io_job(KestrelIoWorker *w) {
    pthread_mutex_lock(&w->mu);
    while (!w->job_done) {
        pthread_cond_wait(&w->cv_done, &w->mu);
    }
    int rc = w->job_rc;
    pthread_mutex_unlock(&w->mu);
    return rc;
}

static void compute_tile_rows(const uint8_t *tile_data, int tile_rows, int n_blk,
                              const LilaQ8_32x2Block *qx, float *out_tile, int n_threads) {
    if (n_threads <= 1 || tile_rows < 32) {
        q4_0x2_matvec_range(out_tile, tile_data, qx, 0, tile_rows, n_blk);
        return;
    }
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int chunk = (tile_rows + nth - 1) / nth;
        int r0 = tid * chunk;
        int r1 = r0 + chunk;
        if (r1 > tile_rows) r1 = tile_rows;
        if (r0 < r1) {
            q4_0x2_matvec_range(out_tile, tile_data, qx, r0, r1, n_blk);
        }
    }
}

static void calc_aligned_span(uint64_t file_off, size_t payload_bytes,
                              uint64_t *aligned_off, size_t *aligned_len, size_t *head_pad) {
    uint64_t a0 = align_down_u64(file_off, KESTREL_ALIGN);
    uint64_t a1 = align_up_u64(file_off + (uint64_t)payload_bytes, KESTREL_ALIGN);
    *aligned_off = a0;
    *aligned_len = (size_t)(a1 - a0);
    *head_pad = (size_t)(file_off - a0);
}

int kestrel_stream_matvec_q4_0x2(KestrelTileStreamer *ks,
                                 int fd_odirect,
                                 uint64_t file_offset,
                                 int rows,
                                 int cols,
                                 const LilaQ8_32x2Block *qx,
                                 float *out,
                                 KestrelStats *stats_out) {
    if (!ks || fd_odirect < 0 || rows <= 0 || cols <= 0 || !qx || !out) return -1;
    KestrelIoWorker *w = (KestrelIoWorker *)ks->impl;
    int n_blk = (cols + 63) / 64;
    size_t row_bytes = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
    int rows_per_tile = (int)(ks->tile_bytes / row_bytes);
    if (rows_per_tile < 4) rows_per_tile = 4;
    rows_per_tile = (rows_per_tile / 4) * 4;
    if (rows_per_tile <= 0) rows_per_tile = 4;
    if ((size_t)rows_per_tile * row_bytes + 2u * (size_t)KESTREL_ALIGN > ks->slot_cap) {
        rows_per_tile = (int)((ks->slot_cap - 2u * (size_t)KESTREL_ALIGN) / row_bytes);
    }

    int n_tiles = (rows + rows_per_tile - 1) / rows_per_tile;
    pthread_mutex_lock(&w->mu);
    w->last_io_ms = 0.0;
    pthread_mutex_unlock(&w->mu);

    double t_wall0 = kestrel_now_ms();
    double comp_ms = 0.0;
    uint64_t bytes_read = 0;

    /* Submit tile 0 */
    int r0 = 0;
    int rc0 = (rows < rows_per_tile) ? rows : rows_per_tile;
    uint64_t aoff0 = 0;
    size_t alen0 = 0, pad0 = 0;
    calc_aligned_span(file_offset, (size_t)rc0 * row_bytes, &aoff0, &alen0, &pad0);
    submit_io_job(w, fd_odirect, ks->slot[0], alen0, aoff0);
    bytes_read += alen0;

    for (int t = 0; t < n_tiles; ++t) {
        if (wait_io_job(w) != 0) return -1;
        int cur_slot = t & 1;
        size_t cur_pad = pad0;
        int cur_r0 = r0;
        int cur_rc = rc0;

        /* Prefetch tile t+1 into the other slot while CPU computes tile t */
        if (t + 1 < n_tiles) {
            int next_slot = (t + 1) & 1;
            r0 = (t + 1) * rows_per_tile;
            rc0 = rows - r0;
            if (rc0 > rows_per_tile) rc0 = rows_per_tile;
            uint64_t foff = file_offset + (uint64_t)r0 * (uint64_t)row_bytes;
            calc_aligned_span(foff, (size_t)rc0 * row_bytes, &aoff0, &alen0, &pad0);
            submit_io_job(w, fd_odirect, ks->slot[next_slot], alen0, aoff0);
            bytes_read += alen0;
        }

        double tc0 = kestrel_now_ms();
        compute_tile_rows(ks->slot[cur_slot] + cur_pad, cur_rc, n_blk, qx, out + cur_r0, ks->n_threads);
        comp_ms += kestrel_now_ms() - tc0;
    }

    if (stats_out) {
        stats_out->wall_ms = kestrel_now_ms() - t_wall0;
        pthread_mutex_lock(&w->mu);
        stats_out->io_ms = w->last_io_ms;
        pthread_mutex_unlock(&w->mu);
        stats_out->compute_ms = comp_ms;
        stats_out->staging_mib = (double)(2.0 * (double)ks->slot_cap) / (1024.0 * 1024.0);
        stats_out->n_tiles = n_tiles;
        stats_out->bytes_read = bytes_read;
    }
    return 0;
}

int kestrel_seq_matvec_q4_0x2(KestrelTileStreamer *ks,
                              int fd_odirect,
                              uint64_t file_offset,
                              int rows,
                              int cols,
                              const LilaQ8_32x2Block *qx,
                              float *out,
                              KestrelStats *stats_out) {
    if (!ks || fd_odirect < 0 || rows <= 0 || cols <= 0 || !qx || !out) return -1;
    int n_blk = (cols + 63) / 64;
    size_t row_bytes = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
    int rows_per_tile = (int)(ks->tile_bytes / row_bytes);
    if (rows_per_tile < 4) rows_per_tile = 4;
    rows_per_tile = (rows_per_tile / 4) * 4;
    if ((size_t)rows_per_tile * row_bytes + 2u * (size_t)KESTREL_ALIGN > ks->slot_cap) {
        rows_per_tile = (int)((ks->slot_cap - 2u * (size_t)KESTREL_ALIGN) / row_bytes);
    }

    int n_tiles = (rows + rows_per_tile - 1) / rows_per_tile;
    double t_wall0 = kestrel_now_ms();
    double io_ms = 0.0, comp_ms = 0.0;
    uint64_t bytes_read = 0;

    for (int t = 0; t < n_tiles; ++t) {
        int r0 = t * rows_per_tile;
        int rc = rows - r0;
        if (rc > rows_per_tile) rc = rows_per_tile;
        uint64_t aoff = 0;
        size_t alen = 0, pad = 0;
        calc_aligned_span(file_offset + (uint64_t)r0 * (uint64_t)row_bytes, (size_t)rc * row_bytes, &aoff, &alen, &pad);

        double ti0 = kestrel_now_ms();
        if (pread_exact_odirect(fd_odirect, ks->slot[0], alen, aoff) != 0) return -1;
        io_ms += kestrel_now_ms() - ti0;
        bytes_read += alen;

        double tc0 = kestrel_now_ms();
        compute_tile_rows(ks->slot[0] + pad, rc, n_blk, qx, out + r0, ks->n_threads);
        comp_ms += kestrel_now_ms() - tc0;
    }

    if (stats_out) {
        stats_out->wall_ms = kestrel_now_ms() - t_wall0;
        stats_out->io_ms = io_ms;
        stats_out->compute_ms = comp_ms;
        stats_out->staging_mib = (double)ks->slot_cap / (1024.0 * 1024.0);
        stats_out->n_tiles = n_tiles;
        stats_out->bytes_read = bytes_read;
    }
    return 0;
}
