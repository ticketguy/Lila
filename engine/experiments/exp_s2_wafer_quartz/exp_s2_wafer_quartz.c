/*
 * Exp S2: Wafer-Stream (256 KiB Async O_DIRECT Ring) + Quartz Runner
 *         (Fixed-RAM Hot-Tile Cache + Shared-Wafer B=1,2,4 Compute)
 *
 * Pits storage-native execution against OS mmap on a 1.0 GiB tiled model
 * built from real Q4_REPACK weights of lila_qwen35_08b_v26_r4.asi.
 *
 * Zero edits to source/engine/asi/ or source/engine/runtime/.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_v2.h"
#include "asi_platform.h"
#include "asi_cpu.h"
#include "q4k.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Constants & Wafer Format (256 KiB aligned tiles, 4096 tiles = 1.0 GiB)
 * ========================================================================== */

#define WAFER_MAGIC         0x52464157u /* "WAFR" */
#define WAFER_BYTES         262144u     /* 256 KiB */
#define WAFER_HEADER_BYTES  64u
#define WAFER_K             1024u
#define WAFER_N_BLK         (WAFER_K / 64u) /* 16 blocks */
#define WAFER_ROW_BYTES     (WAFER_N_BLK * Q4_REPACK_BLOCK_SIZE) /* 16 * 34 = 544 B */
#define WAFER_ROWS          480u        /* 480 * 544 = 261,120 B; fits in 256 KiB - 64 B */
#define WAFER_PAYLOAD_BYTES (WAFER_ROWS * WAFER_ROW_BYTES) /* 261,120 B */
#define WAFER_COUNT         4096u       /* 4096 * 256 KiB = 1.0 GiB (1,073,741,824 B) */
#define WAFER_FILE_BYTES    ((uint64_t)WAFER_COUNT * (uint64_t)WAFER_BYTES)

#define DEFAULT_WAFER_PATH  "/tmp/exp_s2_wafer_1g.bin"
#define DEFAULT_MODEL_PATH  "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"

/* Regime 5: Skewed / MoE / Energy-Shell configuration */
#define QUARTZ_HOT_TILES    1024u       /* 25% = 256 MiB pinned in RAM */
#define QUARTZ_COLD_TILES   (WAFER_COUNT - QUARTZ_HOT_TILES) /* 3072 = 768 MiB */
#define QUARTZ_N_EXPERTS    8u
#define QUARTZ_EXPERT_TILES (QUARTZ_COLD_TILES / QUARTZ_N_EXPERTS) /* 384 tiles = 96 MiB */
#define QUARTZ_ACTIVE_EXPERTS 2u        /* 2-of-8 experts = 768 cold tiles = 192 MiB */
#define QUARTZ_TOKENS_PER_RUN 5u

/* Wafer-Stream Ring Configuration */
#define DEFAULT_RING_SLOTS  32u         /* 32 * 256 KiB = 8 MiB */
#define DEFAULT_IO_QD       16u
#define COMPUTE_THREADS     2u          /* 2 physical cores (0,2) */
#define MMAP_WINDOW_TILES   32u         /* 8 MiB bounded window for Regime 2 */

typedef struct {
    uint32_t magic;
    uint32_t tile_id;
    uint32_t n_rows;
    uint32_t n_blk;
    uint32_t row_bytes;
    uint32_t payload_bytes;
    uint32_t reserved[10];
} WaferHeader;

_Static_assert(sizeof(WaferHeader) == WAFER_HEADER_BYTES, "WaferHeader must be 64 bytes");

/* ============================================================================
 * Timing, Memory, Page-Cache & Fault Helpers
 * ========================================================================== */

static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void *alloc_aligned_4k(size_t size)
{
    void *ptr = NULL;
    size_t padded = (size + 4095u) & ~((size_t)4095u);
    if (posix_memalign(&ptr, 4096u, padded) != 0) return NULL;
    return ptr;
}

static void drop_page_cache(const char *path, uint64_t size_bytes)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    (void)posix_fadvise(fd, 0, (off_t)size_bytes, POSIX_FADV_DONTNEED);
    close(fd);
}

static int probe_mincore(const char *path, uint64_t size_bytes,
                         uint64_t *out_res, uint64_t *out_tot)
{
    *out_res = 0;
    *out_tot = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    uint64_t n_pages = size_bytes / page_sz;
    void *map = mmap(NULL, (size_t)size_bytes, PROT_NONE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -1;
    }
    unsigned char *vec = (unsigned char *)calloc((size_t)n_pages, 1u);
    if (!vec) {
        munmap(map, (size_t)size_bytes);
        close(fd);
        return -1;
    }
    int rc = mincore(map, (size_t)size_bytes, vec);
    if (rc == 0) {
        uint64_t res = 0;
        for (uint64_t i = 0; i < n_pages; i++) {
            if (vec[i] & 1u) res++;
        }
        *out_res = res;
        *out_tot = n_pages;
    }
    free(vec);
    munmap(map, (size_t)size_bytes);
    close(fd);
    return rc;
}

static void read_proc_rss_kb(uint64_t *out_vmrss_kb, uint64_t *out_vmhwm_kb)
{
    *out_vmrss_kb = 0;
    *out_vmhwm_kb = 0;
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            (void)sscanf(line + 6, "%" SCNu64, out_vmrss_kb);
        } else if (strncmp(line, "VmHWM:", 6) == 0) {
            (void)sscanf(line + 6, "%" SCNu64, out_vmhwm_kb);
        }
    }
    fclose(f);
}

static long get_majflt(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
    return 0;
}

/* ============================================================================
 * 1. Build 1.0 GiB Tiled Wafer File from Real Q4_REPACK Weights
 * ========================================================================== */

static int build_wafer_file(const char *model_path, const char *wafer_path)
{
    printf("[BUILD] Opening model: %s\n", model_path);
    AsiV2Cartridge cart;
    char err[256];
    if (asi_v2_open(model_path, &cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "asi_v2_open failed: %s\n", err);
        return -1;
    }

    /* Collect all ASI_QUANT_Q4_REPACK tensors */
    uint64_t total_q4_bytes = 0;
    uint32_t n_q4_tensors = 0;
    for (uint32_t i = 0; i < cart.n_tensors; i++) {
        if (cart.tensors[i].quant_type == ASI_QUANT_Q4_REPACK) {
            total_q4_bytes += cart.tensors[i].data_size;
            n_q4_tensors++;
        }
    }
    if (total_q4_bytes < WAFER_PAYLOAD_BYTES) {
        fprintf(stderr, "Not enough Q4_REPACK bytes in model (%llu)\n",
                (unsigned long long)total_q4_bytes);
        asi_v2_close(&cart);
        return -1;
    }
    printf("[BUILD] Found %u Q4_REPACK tensors totaling %.2f MiB\n",
           n_q4_tensors, (double)total_q4_bytes / (1024.0 * 1024.0));

    uint8_t *pool = (uint8_t *)malloc((size_t)total_q4_bytes);
    if (!pool) {
        fprintf(stderr, "Failed to allocate Q4_REPACK pool\n");
        asi_v2_close(&cart);
        return -1;
    }
    uint64_t pool_pos = 0;
    for (uint32_t i = 0; i < cart.n_tensors; i++) {
        if (cart.tensors[i].quant_type == ASI_QUANT_Q4_REPACK) {
            memcpy(pool + pool_pos, cart.weights_data + cart.tensors[i].data_offset,
                   (size_t)cart.tensors[i].data_size);
            pool_pos += cart.tensors[i].data_size;
        }
    }
    asi_v2_close(&cart);

    int fd = open(wafer_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        perror("open wafer_path for write");
        free(pool);
        return -1;
    }

    uint8_t *wafer_buf = (uint8_t *)alloc_aligned_4k(WAFER_BYTES);
    if (!wafer_buf) {
        close(fd);
        free(pool);
        return -1;
    }

    double t0 = now_sec();
    uint64_t src_cursor = 0;
    for (uint32_t t = 0; t < WAFER_COUNT; t++) {
        memset(wafer_buf, 0, WAFER_BYTES);
        WaferHeader *hdr = (WaferHeader *)wafer_buf;
        hdr->magic = WAFER_MAGIC;
        hdr->tile_id = t;
        hdr->n_rows = WAFER_ROWS;
        hdr->n_blk = WAFER_N_BLK;
        hdr->row_bytes = WAFER_ROW_BYTES;
        hdr->payload_bytes = WAFER_PAYLOAD_BYTES;

        uint8_t *dst = wafer_buf + WAFER_HEADER_BYTES;
        uint64_t rem = WAFER_PAYLOAD_BYTES;
        while (rem > 0) {
            uint64_t avail = total_q4_bytes - src_cursor;
            uint64_t chunk = (rem < avail) ? rem : avail;
            memcpy(dst, pool + src_cursor, (size_t)chunk);
            dst += chunk;
            rem -= chunk;
            src_cursor += chunk;
            if (src_cursor >= total_q4_bytes) src_cursor = 0;
        }

        size_t written = 0;
        while (written < WAFER_BYTES) {
            ssize_t w = write(fd, wafer_buf + written, WAFER_BYTES - written);
            if (w < 0) {
                if (errno == EINTR) continue;
                perror("write wafer");
                free(wafer_buf);
                close(fd);
                free(pool);
                return -1;
            }
            written += (size_t)w;
        }
    }
    fsync(fd);
    close(fd);
    drop_page_cache(wafer_path, WAFER_FILE_BYTES);

    double dt = now_sec() - t0;
    uint64_t res = 0, tot = 0;
    probe_mincore(wafer_path, WAFER_FILE_BYTES, &res, &tot);
    printf("[BUILD] Wrote %s (%.2f GiB, %u x 256 KiB wafers) in %.2f s; mincore=%llu/%llu (%.2f%%)\n",
           wafer_path, (double)WAFER_FILE_BYTES / (1024.0 * 1024.0 * 1024.0),
           WAFER_COUNT, dt, (unsigned long long)res, (unsigned long long)tot,
           tot ? (100.0 * (double)res / (double)tot) : 0.0);

    free(wafer_buf);
    free(pool);
    return 0;
}

/* ============================================================================
 * 2. Deterministic Input Vectors & Shared Compute Kernel
 * ========================================================================== */

static void init_candidate_inputs(float *x_vecs, LilaQ8_64Block *qx_single,
                                  LilaQ8_64Block *qx_strided, int B)
{
    for (int b = 0; b < B; b++) {
        float *xv = x_vecs + (size_t)b * WAFER_K;
        uint64_t s = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(b + 1) * 0xBF58476D1CE4E5B9ULL;
        for (uint32_t i = 0; i < WAFER_K; i++) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            uint64_t r = s * 0x2545F4914F6CDD1DULL;
            xv[i] = ((float)(int32_t)(r >> 40) / (float)(1 << 23)) * 0.5f;
        }
        if (qx_single && b == 0) {
            quantize_vec_q8_64(qx_single, xv, WAFER_K);
        }
        if (qx_strided) {
            quantize_vec_q8_64_strided(qx_strided + b, B, xv, WAFER_K);
        }
    }
}

static inline void compute_wafer(const uint8_t *wafer_buf, uint32_t tile_id,
                                 const LilaQ8_64Block *qx_single,
                                 const LilaQ8_64Block *qx_strided,
                                 int B, float *out_all)
{
    const uint8_t *w = wafer_buf + WAFER_HEADER_BYTES;
    float *out_base = out_all + (size_t)tile_id * WAFER_ROWS;
    if (B == 1) {
        q4_repack_matvec_range(out_base, w, qx_single, 0, (int)WAFER_ROWS, (int)WAFER_N_BLK);
    } else {
        q4_repack_matmul_batch_q8_range(out_base, w, qx_strided, B, 0, (int)WAFER_ROWS,
                                        (int)(WAFER_COUNT * WAFER_ROWS), (int)WAFER_N_BLK);
    }
}

/* ============================================================================
 * 3. mmap Execution Engines (Regimes 1, 2, and 5-mmap)
 * ========================================================================== */

typedef struct {
    const uint8_t        *map;
    const uint32_t       *tile_list;
    uint32_t              n_tiles;
    uint32_t              use_madvise; /* 0 = cold mmap, 1 = bounded WILLNEED/DONTNEED */
    const LilaQ8_64Block *qx;
    float                *out_all;
    atomic_uint           next_idx;
} MmapExecCtx;

static void *mmap_worker_fn(void *arg)
{
    MmapExecCtx *ctx = (MmapExecCtx *)arg;
    for (;;) {
        uint32_t idx = atomic_fetch_add_explicit(&ctx->next_idx, 1u, memory_order_relaxed);
        if (idx >= ctx->n_tiles) break;
        uint32_t tid = ctx->tile_list ? ctx->tile_list[idx] : idx;
        const uint8_t *wbuf = ctx->map + (size_t)tid * WAFER_BYTES;
        compute_wafer(wbuf, tid, ctx->qx, NULL, 1, ctx->out_all);
    }
    return NULL;
}

static int run_mmap_cold(const char *path, const LilaQ8_64Block *qx, float *out_all)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    void *map = mmap(NULL, (size_t)WAFER_FILE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -1;
    }

    MmapExecCtx ctx = {
        .map = (const uint8_t *)map,
        .tile_list = NULL,
        .n_tiles = WAFER_COUNT,
        .use_madvise = 0,
        .qx = qx,
        .out_all = out_all,
    };
    atomic_init(&ctx.next_idx, 0u);

    pthread_t th[COMPUTE_THREADS];
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) {
        pthread_create(&th[i], NULL, mmap_worker_fn, &ctx);
    }
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) {
        pthread_join(th[i], NULL);
    }

    munmap(map, (size_t)WAFER_FILE_BYTES);
    close(fd);
    return 0;
}

static int run_mmap_bounded(const char *path, const uint32_t *tile_list, uint32_t n_tiles,
                            const LilaQ8_64Block *qx, float *out_all)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    void *map = mmap(NULL, (size_t)WAFER_FILE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -1;
    }
    uint8_t *base = (uint8_t *)map;

    uint32_t win = MMAP_WINDOW_TILES;
    /* Prefetch first window */
    uint32_t first_end = (win < n_tiles) ? win : n_tiles;
    if (!tile_list) {
        madvise(base, (size_t)first_end * WAFER_BYTES, MADV_WILLNEED);
    } else {
        for (uint32_t j = 0; j < first_end; j++) {
            madvise(base + (size_t)tile_list[j] * WAFER_BYTES, WAFER_BYTES, MADV_WILLNEED);
        }
    }

    for (uint32_t start = 0; start < n_tiles; start += win) {
        uint32_t end = start + win;
        if (end > n_tiles) end = n_tiles;

        /* Prefetch next window */
        uint32_t nstart = end;
        uint32_t nend = nstart + win;
        if (nend > n_tiles) nend = n_tiles;
        if (nstart < n_tiles) {
            if (!tile_list) {
                madvise(base + (size_t)nstart * WAFER_BYTES,
                        (size_t)(nend - nstart) * WAFER_BYTES, MADV_WILLNEED);
            } else {
                for (uint32_t j = nstart; j < nend; j++) {
                    madvise(base + (size_t)tile_list[j] * WAFER_BYTES, WAFER_BYTES, MADV_WILLNEED);
                }
            }
        }

        /* Compute current window on 2 threads */
        MmapExecCtx ctx = {
            .map = base + (tile_list ? 0 : (size_t)start * WAFER_BYTES),
            .tile_list = tile_list ? (tile_list + start) : NULL,
            .n_tiles = end - start,
            .qx = qx,
            .out_all = out_all,
        };
        /* Note: if tile_list is NULL, we need tile_id = start + idx! */
        if (!tile_list) {
            /* Compute directly with 2 threads using a local tile_list or offset */
            uint32_t local_ids[MMAP_WINDOW_TILES];
            for (uint32_t j = 0; j < end - start; j++) local_ids[j] = start + j;
            ctx.map = base;
            ctx.tile_list = local_ids;
            atomic_init(&ctx.next_idx, 0u);
            pthread_t th[COMPUTE_THREADS];
            for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_create(&th[i], NULL, mmap_worker_fn, &ctx);
            for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_join(th[i], NULL);
        } else {
            atomic_init(&ctx.next_idx, 0u);
            pthread_t th[COMPUTE_THREADS];
            for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_create(&th[i], NULL, mmap_worker_fn, &ctx);
            for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_join(th[i], NULL);
        }

        /* Evict current window */
        if (!tile_list) {
            madvise(base + (size_t)start * WAFER_BYTES,
                    (size_t)(end - start) * WAFER_BYTES, MADV_DONTNEED);
        } else {
            for (uint32_t j = start; j < end; j++) {
                madvise(base + (size_t)tile_list[j] * WAFER_BYTES, WAFER_BYTES, MADV_DONTNEED);
            }
        }
    }

    munmap(map, (size_t)WAFER_FILE_BYTES);
    close(fd);
    return 0;
}

/* ============================================================================
 * 4. Wafer-Stream: 256 KiB Async O_DIRECT Ring + Live AVX2 Compute Overlap
 * ========================================================================== */

typedef struct {
    uint8_t *buf;
    uint32_t tile_id;
} WaferSlot;

typedef struct {
    int                   fd_direct;
    uint32_t              ring_slots;
    uint32_t              io_qd;
    WaferSlot            *slots;
    uint32_t             *free_q;
    uint32_t              free_head, free_tail, free_count;
    uint32_t             *ready_q;
    uint32_t              ready_head, ready_tail, ready_count;
    pthread_mutex_t       mu;
    pthread_cond_t        cond_free;
    pthread_cond_t        cond_ready;

    const uint32_t       *tile_list;
    uint32_t              n_tiles;
    uint32_t              next_io_idx;
    uint32_t              completed_tiles;
    int                   io_error;

    const LilaQ8_64Block *qx_single;
    const LilaQ8_64Block *qx_strided;
    int                   B;
    float                *out_all;
} WaferStreamCtx;

static void *wafer_io_worker(void *arg)
{
    WaferStreamCtx *ws = (WaferStreamCtx *)arg;
    for (;;) {
        pthread_mutex_lock(&ws->mu);
        while (ws->free_count == 0 && ws->next_io_idx < ws->n_tiles && !ws->io_error) {
            pthread_cond_wait(&ws->cond_free, &ws->mu);
        }
        if (ws->next_io_idx >= ws->n_tiles || ws->io_error) {
            pthread_mutex_unlock(&ws->mu);
            break;
        }
        uint32_t idx = ws->next_io_idx++;
        uint32_t slot_idx = ws->free_q[ws->free_head];
        ws->free_head = (ws->free_head + 1u) % ws->ring_slots;
        ws->free_count--;
        pthread_mutex_unlock(&ws->mu);

        uint32_t tid = ws->tile_list ? ws->tile_list[idx] : idx;
        uint64_t offset = (uint64_t)tid * WAFER_BYTES;
        size_t done = 0;
        uint8_t *dst = ws->slots[slot_idx].buf;
        while (done < WAFER_BYTES) {
            ssize_t r = pread(ws->fd_direct, dst + done, WAFER_BYTES - done, (off_t)(offset + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                ws->io_error = errno ? errno : EIO;
                break;
            }
            if (r == 0) {
                ws->io_error = EIO;
                break;
            }
            done += (size_t)r;
        }
        ws->slots[slot_idx].tile_id = tid;

        pthread_mutex_lock(&ws->mu);
        if (ws->io_error) {
            pthread_cond_broadcast(&ws->cond_ready);
            pthread_cond_broadcast(&ws->cond_free);
            pthread_mutex_unlock(&ws->mu);
            break;
        }
        ws->ready_q[ws->ready_tail] = slot_idx;
        ws->ready_tail = (ws->ready_tail + 1u) % ws->ring_slots;
        ws->ready_count++;
        pthread_cond_signal(&ws->cond_ready);
        pthread_mutex_unlock(&ws->mu);
    }
    return NULL;
}

static void *wafer_compute_worker(void *arg)
{
    WaferStreamCtx *ws = (WaferStreamCtx *)arg;
    for (;;) {
        pthread_mutex_lock(&ws->mu);
        while (ws->ready_count == 0 && ws->completed_tiles < ws->n_tiles && !ws->io_error) {
            pthread_cond_wait(&ws->cond_ready, &ws->mu);
        }
        if ((ws->ready_count == 0 && ws->completed_tiles >= ws->n_tiles) || ws->io_error) {
            pthread_mutex_unlock(&ws->mu);
            break;
        }
        uint32_t slot_idx = ws->ready_q[ws->ready_head];
        ws->ready_head = (ws->ready_head + 1u) % ws->ring_slots;
        ws->ready_count--;
        pthread_mutex_unlock(&ws->mu);

        uint32_t tid = ws->slots[slot_idx].tile_id;
        compute_wafer(ws->slots[slot_idx].buf, tid, ws->qx_single, ws->qx_strided, ws->B, ws->out_all);

        pthread_mutex_lock(&ws->mu);
        ws->free_q[ws->free_tail] = slot_idx;
        ws->free_tail = (ws->free_tail + 1u) % ws->ring_slots;
        ws->free_count++;
        ws->completed_tiles++;
        if (ws->completed_tiles >= ws->n_tiles) {
            pthread_cond_broadcast(&ws->cond_ready);
        }
        pthread_cond_signal(&ws->cond_free);
        pthread_mutex_unlock(&ws->mu);
    }
    return NULL;
}

typedef struct {
    int        fd_direct;
    uint32_t   ring_slots;
    uint32_t   io_qd;
    WaferSlot *slots;
    uint32_t  *free_q;
    uint32_t  *ready_q;
} WaferStreamEngine;

static int wafer_stream_init(WaferStreamEngine *eng, const char *path,
                             uint32_t ring_slots, uint32_t io_qd)
{
    memset(eng, 0, sizeof(*eng));
    eng->fd_direct = open(path, O_RDONLY | O_DIRECT);
    if (eng->fd_direct < 0) {
        perror("open O_DIRECT");
        return -1;
    }
    eng->ring_slots = ring_slots;
    eng->io_qd = io_qd;
    eng->slots = (WaferSlot *)calloc(ring_slots, sizeof(WaferSlot));
    eng->free_q = (uint32_t *)calloc(ring_slots, sizeof(uint32_t));
    eng->ready_q = (uint32_t *)calloc(ring_slots, sizeof(uint32_t));
    for (uint32_t i = 0; i < ring_slots; i++) {
        eng->slots[i].buf = (uint8_t *)alloc_aligned_4k(WAFER_BYTES);
        if (!eng->slots[i].buf) return -1;
    }
    return 0;
}

static void wafer_stream_destroy(WaferStreamEngine *eng)
{
    if (eng->fd_direct >= 0) close(eng->fd_direct);
    if (eng->slots) {
        for (uint32_t i = 0; i < eng->ring_slots; i++) free(eng->slots[i].buf);
        free(eng->slots);
    }
    free(eng->free_q);
    free(eng->ready_q);
}

static int wafer_stream_run(WaferStreamEngine *eng, const uint32_t *tile_list, uint32_t n_tiles,
                            const LilaQ8_64Block *qx_single, const LilaQ8_64Block *qx_strided,
                            int B, float *out_all)
{
    WaferStreamCtx ws;
    memset(&ws, 0, sizeof(ws));
    ws.fd_direct = eng->fd_direct;
    ws.ring_slots = eng->ring_slots;
    ws.io_qd = eng->io_qd;
    ws.slots = eng->slots;
    ws.free_q = eng->free_q;
    ws.ready_q = eng->ready_q;
    for (uint32_t i = 0; i < eng->ring_slots; i++) ws.free_q[i] = i;
    ws.free_count = eng->ring_slots;
    ws.tile_list = tile_list;
    ws.n_tiles = n_tiles;
    ws.qx_single = qx_single;
    ws.qx_strided = qx_strided;
    ws.B = B;
    ws.out_all = out_all;

    pthread_mutex_init(&ws.mu, NULL);
    pthread_cond_init(&ws.cond_free, NULL);
    pthread_cond_init(&ws.cond_ready, NULL);

    pthread_t *io_th = (pthread_t *)calloc(eng->io_qd, sizeof(pthread_t));
    pthread_t comp_th[COMPUTE_THREADS];

    for (uint32_t i = 0; i < eng->io_qd; i++) {
        pthread_create(&io_th[i], NULL, wafer_io_worker, &ws);
    }
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) {
        pthread_create(&comp_th[i], NULL, wafer_compute_worker, &ws);
    }
    for (uint32_t i = 0; i < eng->io_qd; i++) pthread_join(io_th[i], NULL);
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_join(comp_th[i], NULL);

    free(io_th);
    pthread_mutex_destroy(&ws.mu);
    pthread_cond_destroy(&ws.cond_free);
    pthread_cond_destroy(&ws.cond_ready);
    return ws.io_error ? -1 : 0;
}

/* ============================================================================
 * 5. Quartz Runner: Fixed 256 MiB Hot-Tile Cache + Wafer-Stream Cold Tiles
 * ========================================================================== */

typedef struct {
    uint8_t              *hot_cache; /* QUARTZ_HOT_TILES * WAFER_BYTES = 256 MiB */
    const LilaQ8_64Block *qx;
    float                *out_all;
    atomic_uint           next_hot;
} QuartzHotCtx;

static void *quartz_hot_worker(void *arg)
{
    QuartzHotCtx *qc = (QuartzHotCtx *)arg;
    for (;;) {
        uint32_t tid = atomic_fetch_add_explicit(&qc->next_hot, 1u, memory_order_relaxed);
        if (tid >= QUARTZ_HOT_TILES) break;
        compute_wafer(qc->hot_cache + (size_t)tid * WAFER_BYTES, tid, qc->qx, NULL, 1, qc->out_all);
    }
    return NULL;
}

static int quartz_load_hot_cache(const char *path, uint8_t *hot_cache)
{
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -1;
    uint64_t total = (uint64_t)QUARTZ_HOT_TILES * WAFER_BYTES;
    uint64_t done = 0;
    while (done < total) {
        size_t chunk = (total - done > (4u * 1024u * 1024u)) ? (4u * 1024u * 1024u) : (size_t)(total - done);
        ssize_t r = pread(fd, hot_cache + done, chunk, (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (r == 0) break;
        done += (uint64_t)r;
    }
    close(fd);
    return (done == total) ? 0 : -1;
}

static void quartz_compute_hot(uint8_t *hot_cache, const LilaQ8_64Block *qx, float *out_all)
{
    QuartzHotCtx qc = { .hot_cache = hot_cache, .qx = qx, .out_all = out_all };
    atomic_init(&qc.next_hot, 0u);
    pthread_t th[COMPUTE_THREADS];
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_create(&th[i], NULL, quartz_hot_worker, &qc);
    for (uint32_t i = 0; i < COMPUTE_THREADS; i++) pthread_join(th[i], NULL);
}

static void build_moe_token_tiles(uint32_t tok, uint32_t *cold_tiles, uint32_t *all_active_tiles)
{
    uint32_t e0 = tok % QUARTZ_N_EXPERTS;
    uint32_t e1 = (tok * 3u + 1u) % QUARTZ_N_EXPERTS;
    if (e1 == e0) e1 = (e0 + 1u) % QUARTZ_N_EXPERTS;

    uint32_t c_idx = 0;
    for (uint32_t i = 0; i < QUARTZ_EXPERT_TILES; i++) {
        cold_tiles[c_idx++] = QUARTZ_HOT_TILES + e0 * QUARTZ_EXPERT_TILES + i;
    }
    for (uint32_t i = 0; i < QUARTZ_EXPERT_TILES; i++) {
        cold_tiles[c_idx++] = QUARTZ_HOT_TILES + e1 * QUARTZ_EXPERT_TILES + i;
    }
    if (all_active_tiles) {
        for (uint32_t i = 0; i < QUARTZ_HOT_TILES; i++) all_active_tiles[i] = i;
        for (uint32_t i = 0; i < c_idx; i++) all_active_tiles[QUARTZ_HOT_TILES + i] = cold_tiles[i];
    }
}

/* ============================================================================
 * 6. Bit-Exact Parity Verification
 * ========================================================================== */

static void compare_outputs(const char *label, const float *ref, const float *got, size_t n)
{
    double max_abs = 0.0;
    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = (double)ref[i];
        double b = (double)got[i];
        double d = fabs(a - b);
        if (d > max_abs) max_abs = d;
        dot += a * b;
        n_ref += a * a;
        n_got += b * b;
    }
    double cos_sim = (n_ref > 0.0 && n_got > 0.0) ? (dot / (sqrt(n_ref) * sqrt(n_got))) : 0.0;
    printf("[PARITY] %-34s : max_abs_diff = %.6e, cos = %.7f (%s)\n",
           label, max_abs, cos_sim, (max_abs == 0.0 && cos_sim > 0.9999999) ? "BIT-EXACT" : "DIFF");
}

static int run_parity_suite(const char *wafer_path)
{
    size_t n_out = (size_t)WAFER_COUNT * WAFER_ROWS;
    float *x_vecs = (float *)malloc(4u * WAFER_K * sizeof(float));
    LilaQ8_64Block *qx_s = lila_q8_64_alloc(WAFER_N_BLK);
    LilaQ8_64Block *qx_b2 = lila_q8_64_alloc(2u * WAFER_N_BLK);
    LilaQ8_64Block *qx_b4 = lila_q8_64_alloc(4u * WAFER_N_BLK);
    float *out_mmap = (float *)malloc(n_out * sizeof(float));
    float *out_ws1  = (float *)malloc(n_out * sizeof(float));
    float *out_ws2  = (float *)malloc(2u * n_out * sizeof(float));
    float *out_ws4  = (float *)malloc(4u * n_out * sizeof(float));
    float *out_qtz  = (float *)malloc(n_out * sizeof(float));

    init_candidate_inputs(x_vecs, qx_s, NULL, 4);
    LilaQ8_64Block *qx_c1 = lila_q8_64_alloc(WAFER_N_BLK);
    LilaQ8_64Block *qx_c2 = lila_q8_64_alloc(WAFER_N_BLK);
    LilaQ8_64Block *qx_c3 = lila_q8_64_alloc(WAFER_N_BLK);
    quantize_vec_q8_64(qx_c1, x_vecs + 1u * WAFER_K, WAFER_K);
    quantize_vec_q8_64(qx_c2, x_vecs + 2u * WAFER_K, WAFER_K);
    quantize_vec_q8_64(qx_c3, x_vecs + 3u * WAFER_K, WAFER_K);

    init_candidate_inputs(x_vecs, NULL, qx_b2, 2);
    init_candidate_inputs(x_vecs, NULL, qx_b4, 4);

    float *out_ref1 = (float *)malloc(n_out * sizeof(float));
    float *out_ref2 = (float *)malloc(n_out * sizeof(float));
    float *out_ref3 = (float *)malloc(n_out * sizeof(float));

    run_mmap_cold(wafer_path, qx_s, out_mmap);
    run_mmap_cold(wafer_path, qx_c1, out_ref1);
    run_mmap_cold(wafer_path, qx_c2, out_ref2);
    run_mmap_cold(wafer_path, qx_c3, out_ref3);

    WaferStreamEngine eng;
    if (wafer_stream_init(&eng, wafer_path, DEFAULT_RING_SLOTS, DEFAULT_IO_QD) != 0) return -1;
    wafer_stream_run(&eng, NULL, WAFER_COUNT, qx_s, NULL, 1, out_ws1);
    wafer_stream_run(&eng, NULL, WAFER_COUNT, NULL, qx_b2, 2, out_ws2);
    wafer_stream_run(&eng, NULL, WAFER_COUNT, NULL, qx_b4, 4, out_ws4);

    compare_outputs("mmap vs Wafer-Stream (B=1)", out_mmap, out_ws1, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=2, c0)", out_mmap, out_ws2, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=2, c1)", out_ref1, out_ws2 + n_out, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=4, c0)", out_mmap, out_ws4, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=4, c1)", out_ref1, out_ws4 + n_out, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=4, c2)", out_ref2, out_ws4 + 2 * n_out, n_out);
    compare_outputs("mmap vs Wafer-Stream (B=4, c3)", out_ref3, out_ws4 + 3 * n_out, n_out);

    /* Quartz Runner parity on Token 0 active tiles */
    uint8_t *hot_cache = (uint8_t *)alloc_aligned_4k((size_t)QUARTZ_HOT_TILES * WAFER_BYTES);
    quartz_load_hot_cache(wafer_path, hot_cache);
    uint32_t cold_tiles[QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES];
    uint32_t all_active[QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES];
    build_moe_token_tiles(0, cold_tiles, all_active);

    memset(out_qtz, 0, n_out * sizeof(float));
    quartz_compute_hot(hot_cache, qx_s, out_qtz);
    wafer_stream_run(&eng, cold_tiles, QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES, qx_s, NULL, 1, out_qtz);

    /* Compare active tiles against mmap reference */
    double max_abs = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (uint32_t k = 0; k < QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES; k++) {
        uint32_t tid = all_active[k];
        for (uint32_t r = 0; r < WAFER_ROWS; r++) {
            double a = out_mmap[(size_t)tid * WAFER_ROWS + r];
            double b = out_qtz[(size_t)tid * WAFER_ROWS + r];
            double d = fabs(a - b);
            if (d > max_abs) max_abs = d;
            dot += a * b; nr += a * a; ng += b * b;
        }
    }
    double cos_sim = dot / (sqrt(nr) * sqrt(ng));
    printf("[PARITY] %-34s : max_abs_diff = %.6e, cos = %.7f (%s)\n",
           "mmap vs Quartz Runner (active)", max_abs, cos_sim,
           (max_abs == 0.0 && cos_sim > 0.9999999) ? "BIT-EXACT" : "DIFF");

    wafer_stream_destroy(&eng);
    free(hot_cache);
    free(x_vecs); free(qx_s); free(qx_b2); free(qx_b4);
    free(qx_c1); free(qx_c2); free(qx_c3);
    free(out_mmap); free(out_ws1); free(out_ws2); free(out_ws4); free(out_qtz);
    free(out_ref1); free(out_ref2); free(out_ref3);
    return 0;
}

/* ============================================================================
 * 7. Benchmark Runner for Regimes 1..5
 * ========================================================================== */

static void report_stats(const char *name, int B, double total_bytes_per_pass,
                         double *times, int n_runs,
                         uint64_t mincore_before, uint64_t mincore_after, uint64_t mincore_tot,
                         long majflt_delta)
{
    qsort(times, (size_t)n_runs, sizeof(double), cmp_double);
    double t_min = times[0];
    double t_med = times[n_runs / 2];
    double t_max = times[n_runs - 1];
    double mb_s  = (total_bytes_per_pass / 1e6) / t_med;
    double tok_s = (double)B / t_med;

    uint64_t vmrss_kb = 0, vmhwm_kb = 0;
    read_proc_rss_kb(&vmrss_kb, &vmhwm_kb);

    printf("\n[RESULT] %s (runs=%d, B=%d)\n", name, n_runs, B);
    printf("  Wall Time : median = %.4f s  (min = %.4f s, max = %.4f s)\n", t_med, t_min, t_max);
    printf("  Bandwidth : %.2f MB/s (effective)\n", mb_s);
    printf("  Throughput: %.3f candidate tok/s\n", tok_s);
    printf("  Memory    : Peak RSS (VmHWM) = %.2f MiB, Current VmRSS = %.2f MiB, MajFlt = %ld\n",
           (double)vmhwm_kb / 1024.0, (double)vmrss_kb / 1024.0, majflt_delta);
    printf("  PageCache : mincore before = %llu/%llu (%.2f%%), after = %llu/%llu (%.2f%%)\n",
           (unsigned long long)mincore_before, (unsigned long long)mincore_tot,
           mincore_tot ? 100.0 * (double)mincore_before / (double)mincore_tot : 0.0,
           (unsigned long long)mincore_after, (unsigned long long)mincore_tot,
           mincore_tot ? 100.0 * (double)mincore_after / (double)mincore_tot : 0.0);
}

static int run_regime(const char *wafer_path, const char *regime, int n_runs,
                      uint32_t ring_slots, uint32_t io_qd)
{
    size_t n_out = (size_t)WAFER_COUNT * WAFER_ROWS;
    int B = 1;
    if (strcmp(regime, "r4_b2") == 0) B = 2;
    else if (strcmp(regime, "r4_b4") == 0) B = 4;

    float *x_vecs = (float *)malloc((size_t)B * WAFER_K * sizeof(float));
    LilaQ8_64Block *qx_s = lila_q8_64_alloc(WAFER_N_BLK);
    LilaQ8_64Block *qx_b = lila_q8_64_alloc((size_t)B * WAFER_N_BLK);
    float *out_all = (float *)calloc((size_t)B * n_out, sizeof(float));
    init_candidate_inputs(x_vecs, qx_s, qx_b, B);

    double *times = (double *)calloc((size_t)n_runs, sizeof(double));
    uint64_t mc_before = 0, mc_after = 0, mc_tot = 0;

    WaferStreamEngine eng;
    int use_ws = (strcmp(regime, "r3") == 0 || strcmp(regime, "r4_b2") == 0 ||
                  strcmp(regime, "r4_b4") == 0 || strcmp(regime, "r5_quartz") == 0);
    if (use_ws && wafer_stream_init(&eng, wafer_path, ring_slots, io_qd) != 0) return -1;

    uint8_t *hot_cache = NULL;
    if (strcmp(regime, "r5_quartz") == 0) {
        hot_cache = (uint8_t *)alloc_aligned_4k((size_t)QUARTZ_HOT_TILES * WAFER_BYTES);
        if (!hot_cache || quartz_load_hot_cache(wafer_path, hot_cache) != 0) return -1;
    }

    long flt0 = get_majflt();

    /* Warmup + Timed Runs */
    for (int r = -1; r < n_runs; r++) {
        drop_page_cache(wafer_path, WAFER_FILE_BYTES);
        if (r == n_runs - 1) {
            probe_mincore(wafer_path, WAFER_FILE_BYTES, &mc_before, &mc_tot);
        }

        double t0 = now_sec();
        if (strcmp(regime, "r1") == 0) {
            run_mmap_cold(wafer_path, qx_s, out_all);
        } else if (strcmp(regime, "r2") == 0) {
            run_mmap_bounded(wafer_path, NULL, WAFER_COUNT, qx_s, out_all);
        } else if (strcmp(regime, "r3") == 0) {
            wafer_stream_run(&eng, NULL, WAFER_COUNT, qx_s, NULL, 1, out_all);
        } else if (strcmp(regime, "r4_b2") == 0 || strcmp(regime, "r4_b4") == 0) {
            wafer_stream_run(&eng, NULL, WAFER_COUNT, NULL, qx_b, B, out_all);
        } else if (strcmp(regime, "r5_quartz") == 0) {
            uint32_t cold_tiles[QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES];
            for (uint32_t tok = 0; tok < QUARTZ_TOKENS_PER_RUN; tok++) {
                build_moe_token_tiles(tok, cold_tiles, NULL);
                quartz_compute_hot(hot_cache, qx_s, out_all);
                wafer_stream_run(&eng, cold_tiles, QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES,
                                 qx_s, NULL, 1, out_all);
            }
        } else if (strcmp(regime, "r5_mmap") == 0) {
            uint32_t cold_tiles[QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES];
            uint32_t all_active[QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES];
            uint32_t n_act = QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES;
            for (uint32_t tok = 0; tok < QUARTZ_TOKENS_PER_RUN; tok++) {
                build_moe_token_tiles(tok, cold_tiles, all_active);
                run_mmap_bounded(wafer_path, all_active, n_act, qx_s, out_all);
            }
        } else {
            fprintf(stderr, "Unknown regime: %s\n", regime);
            return -1;
        }
        double dt = now_sec() - t0;

        if (r == n_runs - 1) {
            probe_mincore(wafer_path, WAFER_FILE_BYTES, &mc_after, &mc_tot);
        }
        if (r >= 0) times[r] = dt;
    }

    long flt1 = get_majflt();
    if (strcmp(regime, "r5_quartz") == 0) {
        double active_bytes = (double)QUARTZ_TOKENS_PER_RUN *
                              (double)(QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES) * WAFER_BYTES;
        report_stats("Regime 5: Quartz Runner (256 MiB Hot + 192 MiB Wafer-Stream/tok, 5 toks)",
                     QUARTZ_TOKENS_PER_RUN, active_bytes, times, n_runs,
                     mc_before, mc_after, mc_tot, flt1 - flt0);
    } else if (strcmp(regime, "r5_mmap") == 0) {
        double active_bytes = (double)QUARTZ_TOKENS_PER_RUN *
                              (double)(QUARTZ_HOT_TILES + QUARTZ_ACTIVE_EXPERTS * QUARTZ_EXPERT_TILES) * WAFER_BYTES;
        report_stats("Regime 5: mmap + MADV_DONTNEED (448 MiB active/tok, 5 toks)",
                     QUARTZ_TOKENS_PER_RUN, active_bytes, times, n_runs,
                     mc_before, mc_after, mc_tot, flt1 - flt0);
    } else {
        const char *label = regime;
        if (strcmp(regime, "r1") == 0) label = "Regime 1: Cold mmap baseline (B=1)";
        else if (strcmp(regime, "r2") == 0) label = "Regime 2: Bounded mmap + WILLNEED/DONTNEED (B=1)";
        else if (strcmp(regime, "r3") == 0) label = "Regime 3: Wafer-Stream O_DIRECT Ring (B=1)";
        else if (strcmp(regime, "r4_b2") == 0) label = "Regime 4: Wafer-Stream Shared-Wafer (B=2)";
        else if (strcmp(regime, "r4_b4") == 0) label = "Regime 4: Wafer-Stream Shared-Wafer (B=4)";
        report_stats(label, B, (double)WAFER_FILE_BYTES, times, n_runs,
                     mc_before, mc_after, mc_tot, flt1 - flt0);
    }

    if (use_ws) wafer_stream_destroy(&eng);
    free(hot_cache);
    free(times);
    free(x_vecs);
    free(qx_s);
    free(qx_b);
    free(out_all);
    return 0;
}

int main(int argc, char **argv)
{
    const char *mode = NULL;
    const char *wafer_path = DEFAULT_WAFER_PATH;
    const char *model_path = DEFAULT_MODEL_PATH;
    int n_runs = 3;
    uint32_t ring_slots = DEFAULT_RING_SLOTS;
    uint32_t io_qd = DEFAULT_IO_QD;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--build") == 0) mode = "build";
        else if (strcmp(argv[i], "--parity") == 0) mode = "parity";
        else if (strcmp(argv[i], "--cleanup") == 0) mode = "cleanup";
        else if (strcmp(argv[i], "--regime") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) n_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ring-slots") == 0 && i + 1 < argc) ring_slots = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--qd") == 0 && i + 1 < argc) io_qd = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--wafer") == 0 && i + 1 < argc) wafer_path = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
    }

    if (!mode) {
        fprintf(stderr, "Usage: %s --build | --parity | --regime <r1|r2|r3|r4_b2|r4_b4|r5_quartz|r5_mmap> | --cleanup\n", argv[0]);
        return 1;
    }

    if (strcmp(mode, "build") == 0) return build_wafer_file(model_path, wafer_path);
    if (strcmp(mode, "parity") == 0) return run_parity_suite(wafer_path);
    if (strcmp(mode, "cleanup") == 0) {
        if (unlink(wafer_path) == 0) {
            printf("[CLEANUP] Unlinked %s\n", wafer_path);
            return 0;
        }
        perror("unlink");
        return 1;
    }
    return run_regime(wafer_path, mode, n_runs, ring_slots, io_qd);
}
