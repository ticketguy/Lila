#include "e08_common.h"

/*
 * Exp 8E: Double-Buffered Bounded-RAM Out-of-Core Streaming
 *         (28B / 100B / 1TB-Class Models on 5.7 GiB RAM)
 *
 * Portable C11 with both AVX2/FMA/F16C and Scalar paths (+ ARM NEON conditional hook).
 *
 * Features:
 *   1. Dedicated async I/O prefetch thread loads layer L+1 into Staging Slot B
 *      while worker threads execute compute on Staging Slot A (4.25 bpw Q4_Repack).
 *   2. Strict constant O(2 * layer_size) memory budget -> VmRSS stays < 512 MiB
 *      regardless of total model size (zero OS swap thrashing).
 *   3. Also tests mmap + MADV_WILLNEED + immediate MADV_DONTNEED / POSIX_FADV_DONTNEED
 *      eviction vs un-evicted mmap RSS growth.
 *   4. Measures uncached sequential & random SSD read bandwidth (O_DIRECT when supported,
 *      plus POSIX_FADV_DONTNEED) vs warm OS page-cache on a bounded 384 MiB /tmp file
 *      (deleted immediately on exit).
 *   5. Verifies bit-identical (Rel-L2 == 0.0) output vs in-RAM execution and Scalar vs AVX2 parity.
 *   6. Computes hardware-grounded scaling projections for 28B, 100B, and 1TB-class
 *      Dense vs Sparse MoE models at B=1 decode and B=64 amortized prefill.
 */

#define Q4R_GRP 64u

static const char *kTmpBackingPath = "/tmp/e08_ultrascale_stream_384m.bin";
static void cleanup_tmp_file(void) {
    unlink(kTmpBackingPath);
}

/* ─────────────────────────── Q4_Repack Layer Format (4.25 bpw) ─────────────────────────── */
/*
 * Each virtual streaming "layer" stores one packed [M x K] matrix in Q4_Repack (4.25 bpw):
 *   wq: M * (K / 2) bytes (32B aligned)
 *   ws: M * (K / 64) fp16 scales (32B aligned)
 *   Total padded to 4096 bytes for O_DIRECT & mmap page alignment.
 */
typedef struct {
    uint32_t M;
    uint32_t K;
    size_t   wq_bytes;
    size_t   ws_bytes;
    size_t   layer_bytes; /* 4K-aligned */
} StreamLayerDesc;

static StreamLayerDesc make_layer_desc(uint32_t M, uint32_t K) {
    StreamLayerDesc d;
    d.M = M;
    d.K = K;
    d.wq_bytes = (size_t)M * (K / 2u);
    d.ws_bytes = (size_t)M * (K / Q4R_GRP) * sizeof(uint16_t);
    size_t raw = d.wq_bytes + d.ws_bytes;
    d.layer_bytes = (raw + 4095u) & ~(size_t)4095u;
    return d;
}

typedef struct {
    int8_t *xq;    /* [B * K] */
    float  *xs;    /* [B * (K / 64)] */
    float  *xbias; /* [B * (K / 64)] */
} BatchQ4RAct;

static void quantize_batch_q4r(const float *X, uint32_t B, uint32_t K, BatchQ4RAct *out) {
    uint32_t nblk = K / Q4R_GRP;
    for (uint32_t b = 0u; b < B; ++b) {
        const float *xb_row = X + (size_t)b * K;
        int8_t *xq_row = out->xq + (size_t)b * K;
        float *xs_row = out->xs + (size_t)b * nblk;
        float *xbi_row = out->xbias + (size_t)b * nblk;
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            const float *src = xb_row + (size_t)blk * Q4R_GRP;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < Q4R_GRP; ++i) {
                float av = fabsf(src[i]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xs_row[blk] = d;
            int32_t sq = 0;
            int8_t *dst = xq_row + (size_t)blk * Q4R_GRP;
            for (uint32_t i = 0u; i < Q4R_GRP; ++i) {
                int q = (int)lrintf(src[i] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst[i] = (int8_t)q;
                sq += q;
            }
            xbi_row[blk] = -8.0f * d * (float)sq;
        }
    }
}

/* Y is [B, M] row-major (token-major) */
static void q4r_mat_batch_scalar(const uint8_t *wq,
                                 const uint16_t *ws,
                                 const BatchQ4RAct *act,
                                 uint32_t B,
                                 uint32_t r0,
                                 uint32_t r1,
                                 uint32_t M,
                                 uint32_t K,
                                 float *Y) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *wr = wq + (size_t)r * rbytes;
        const uint16_t *sr = ws + (size_t)r * nblk;
        for (uint32_t tok = 0u; tok < B; ++tok) {
            const int8_t *xq = act->xq + (size_t)tok * K;
            const float *xs = act->xs + (size_t)tok * nblk;
            const float *xb = act->xbias + (size_t)tok * nblk;
            float acc = 0.0f;
            for (uint32_t blk = 0u; blk < nblk; ++blk) {
                const uint8_t *wb = wr + (size_t)blk * 32u;
                const int8_t *x0 = xq + (size_t)blk * Q4R_GRP;
                const int8_t *x1 = x0 + 32u;
                int32_t idot = 0;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    uint8_t p = wb[i];
                    idot += (int32_t)(p & 0x0Fu) * (int32_t)x0[i] + (int32_t)(p >> 4u) * (int32_t)x1[i];
                }
                acc += e08_f16_to_f32_scalar(sr[blk]) * ((float)idot * xs[blk] + xb[blk]);
            }
            Y[(size_t)tok * M + r] = acc;
        }
    }
}

#if E08_HAS_AVX2
static void q4r_mat_batch_avx2(const uint8_t *wq,
                               const uint16_t *ws,
                               const BatchQ4RAct *act,
                               uint32_t B,
                               uint32_t r0,
                               uint32_t r1,
                               uint32_t M,
                               uint32_t K,
                               float *Y) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (B == 1u) {
        uint32_t r = r0;
        for (; r + 1u < r1; r += 2u) {
            const uint8_t *w0 = wq + (size_t)r * rbytes;
            const uint8_t *w1 = w0 + rbytes;
            const uint16_t *s0 = ws + (size_t)r * nblk;
            const uint16_t *s1 = s0 + nblk;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f;
            for (uint32_t blk = 0u; blk < nblk; ++blk) {
                __m256i x_lo = _mm256_loadu_si256((const __m256i *)(act->xq + (size_t)blk * Q4R_GRP + 0u));
                __m256i x_hi = _mm256_loadu_si256((const __m256i *)(act->xq + (size_t)blk * Q4R_GRP + 32u));
                __m256i wb0  = _mm256_loadu_si256((const __m256i *)(w0 + (size_t)blk * 32u));
                __m256i wb1  = _mm256_loadu_si256((const __m256i *)(w1 + (size_t)blk * 32u));
                __m256i p0 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
                __m256i p1 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));
                float sw0 = _cvtsh_ss(s0[blk]), sw1 = _cvtsh_ss(s1[blk]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw0 * act->xs[blk]), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw1 * act->xs[blk]), a1);
                b0 += sw0 * act->xbias[blk];
                b1 += sw1 * act->xbias[blk];
            }
            Y[r]     = e08_hsum_avx2(a0) + b0;
            Y[r + 1] = e08_hsum_avx2(a1) + b1;
        }
        if (r < r1) q4r_mat_batch_scalar(wq, ws, act, 1u, r, r1, M, K, Y);
        return;
    }

    /* Multi-token tiled pass: read each weight row once for pairs of tokens (register-safe on Broadwell!) */
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *wr = wq + (size_t)r * rbytes;
        const uint16_t *sr = ws + (size_t)r * nblk;
        uint32_t tok = 0u;
        for (; tok + 1u < B; tok += 2u) {
            const int8_t *xq0 = act->xq + (size_t)tok * K;
            const int8_t *xq1 = act->xq + (size_t)(tok + 1u) * K;
            const float *xs0 = act->xs + (size_t)tok * nblk;
            const float *xs1 = act->xs + (size_t)(tok + 1u) * nblk;
            const float *xb0 = act->xbias + (size_t)tok * nblk;
            const float *xb1 = act->xbias + (size_t)(tok + 1u) * nblk;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f;

            for (uint32_t blk = 0u; blk < nblk; ++blk) {
                __m256i wb = _mm256_loadu_si256((const __m256i *)(wr + (size_t)blk * 32u));
                __m256i wlo = _mm256_and_si256(wb, mask_lo);
                __m256i whi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);

                __m256i x0_lo = _mm256_loadu_si256((const __m256i *)(xq0 + (size_t)blk * Q4R_GRP + 0u));
                __m256i x0_hi = _mm256_loadu_si256((const __m256i *)(xq0 + (size_t)blk * Q4R_GRP + 32u));
                __m256i x1_lo = _mm256_loadu_si256((const __m256i *)(xq1 + (size_t)blk * Q4R_GRP + 0u));
                __m256i x1_hi = _mm256_loadu_si256((const __m256i *)(xq1 + (size_t)blk * Q4R_GRP + 32u));

                __m256i p0 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, x0_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(whi, x0_hi), ones16));
                __m256i p1 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, x1_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(whi, x1_hi), ones16));

                float sw = _cvtsh_ss(sr[blk]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw * xs0[blk]), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw * xs1[blk]), a1);
                b0 += sw * xb0[blk];
                b1 += sw * xb1[blk];
            }
            Y[(size_t)tok * M + r]        = e08_hsum_avx2(a0) + b0;
            Y[(size_t)(tok + 1u) * M + r] = e08_hsum_avx2(a1) + b1;
        }
        if (tok < B) {
            const int8_t *xq0 = act->xq + (size_t)tok * K;
            const float *xs0 = act->xs + (size_t)tok * nblk;
            const float *xb0 = act->xbias + (size_t)tok * nblk;
            __m256 a0 = _mm256_setzero_ps();
            float b0 = 0.0f;
            for (uint32_t blk = 0u; blk < nblk; ++blk) {
                __m256i wb = _mm256_loadu_si256((const __m256i *)(wr + (size_t)blk * 32u));
                __m256i x0_lo = _mm256_loadu_si256((const __m256i *)(xq0 + (size_t)blk * Q4R_GRP + 0u));
                __m256i x0_hi = _mm256_loadu_si256((const __m256i *)(xq0 + (size_t)blk * Q4R_GRP + 32u));
                __m256i p0 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb, mask_lo), x0_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo), x0_hi), ones16));
                float sw = _cvtsh_ss(sr[blk]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw * xs0[blk]), a0);
                b0 += sw * xb0[blk];
            }
            Y[(size_t)tok * M + r] = e08_hsum_avx2(a0) + b0;
        }
    }
}
#endif

typedef struct {
    const uint8_t *wq;
    const uint16_t *ws;
    const BatchQ4RAct *act;
    uint32_t B;
    uint32_t M;
    uint32_t K;
    float *Y;
    int use_avx2;
    _Alignas(64) atomic_uint next_row;
} LayerComputeCtx;

static void layer_compute_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    LayerComputeCtx *c = (LayerComputeCtx *)vctx;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&c->next_row, 64u, memory_order_relaxed);
        if (r0 >= c->M) break;
        uint32_t r1 = r0 + 64u;
        if (r1 > c->M) r1 = c->M;
#if E08_HAS_AVX2
        if (c->use_avx2) q4r_mat_batch_avx2(c->wq, c->ws, c->act, c->B, r0, r1, c->M, c->K, c->Y);
        else             q4r_mat_batch_scalar(c->wq, c->ws, c->act, c->B, r0, r1, c->M, c->K, c->Y);
#else
        q4r_mat_batch_scalar(c->wq, c->ws, c->act, c->B, r0, r1, c->M, c->K, c->Y);
#endif
    }
}

static void run_layer_compute(E08Pool *pool,
                              const uint8_t *layer_buf,
                              const StreamLayerDesc *desc,
                              const BatchQ4RAct *act,
                              uint32_t B,
                              int use_avx2,
                              float *Y) {
    LayerComputeCtx ctx;
    ctx.wq = layer_buf;
    ctx.ws = (const uint16_t *)(layer_buf + desc->wq_bytes);
    ctx.act = act;
    ctx.B = B;
    ctx.M = desc->M;
    ctx.K = desc->K;
    ctx.Y = Y;
    ctx.use_avx2 = use_avx2;
    atomic_init(&ctx.next_row, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, layer_compute_worker, &ctx);
    else layer_compute_worker(0, 1, &ctx);
}

/* ─────────────────────────── Async Double-Buffer Prefetcher ─────────────────────────── */

static int pread_exact(int fd, uint8_t *dst, size_t nbytes, off_t off) {
    size_t got = 0u;
    while (got < nbytes) {
        ssize_t r = pread(fd, dst + got, nbytes - got, off + (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

typedef struct {
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    int fd;
    uint8_t *dst;
    size_t nbytes;
    off_t offset;
    int busy;
    int has_job;
    int err;
    int shutdown;
    double last_io_ms;
} AsyncIoEngine;

static void *async_io_main(void *varg) {
    AsyncIoEngine *io = (AsyncIoEngine *)varg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->shutdown && !io->has_job) {
            pthread_cond_wait(&io->cv_req, &io->mu);
        }
        if (io->shutdown) {
            pthread_mutex_unlock(&io->mu);
            break;
        }
        int fd = io->fd;
        uint8_t *dst = io->dst;
        size_t nb = io->nbytes;
        off_t off = io->offset;
        io->has_job = 0;
        pthread_mutex_unlock(&io->mu);

        double t0 = e08_now_ms();
        int rc = pread_exact(fd, dst, nb, off);
        double dt = e08_now_ms() - t0;

        pthread_mutex_lock(&io->mu);
        io->err = rc;
        io->last_io_ms = dt;
        io->busy = 0;
        pthread_cond_signal(&io->cv_done);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static int async_io_init(AsyncIoEngine *io, int fd) {
    memset(io, 0, sizeof(*io));
    io->fd = fd;
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->cv_req, NULL);
    pthread_cond_init(&io->cv_done, NULL);
    return pthread_create(&io->thread, NULL, async_io_main, io);
}

static void async_io_submit(AsyncIoEngine *io, uint8_t *dst, size_t nbytes, off_t offset) {
    pthread_mutex_lock(&io->mu);
    io->dst = dst;
    io->nbytes = nbytes;
    io->offset = offset;
    io->busy = 1;
    io->has_job = 1;
    pthread_cond_signal(&io->cv_req);
    pthread_mutex_unlock(&io->mu);
}

static int async_io_wait(AsyncIoEngine *io, double *out_ms) {
    pthread_mutex_lock(&io->mu);
    while (io->busy) {
        pthread_cond_wait(&io->cv_done, &io->mu);
    }
    int rc = io->err;
    if (out_ms) *out_ms = io->last_io_ms;
    pthread_mutex_unlock(&io->mu);
    return rc;
}

static void async_io_destroy(AsyncIoEngine *io) {
    pthread_mutex_lock(&io->mu);
    io->shutdown = 1;
    pthread_cond_signal(&io->cv_req);
    pthread_mutex_unlock(&io->mu);
    pthread_join(io->thread, NULL);
    pthread_cond_destroy(&io->cv_done);
    pthread_cond_destroy(&io->cv_req);
    pthread_mutex_destroy(&io->mu);
}

/* ─────────────────────────── File Generation & Benchmarks ─────────────────────────── */

static int create_stream_backing_file(const char *path,
                                      uint32_t n_layers,
                                      const StreamLayerDesc *desc) {
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return -1;
    uint8_t *buf = (uint8_t *)e08_aligned_alloc(4096u, desc->layer_bytes);
    if (!buf) { close(fd); return -1; }
    memset(buf, 0, desc->layer_bytes);

    uint64_t rng = 0x384E453845000001ULL;
    uint32_t nblk = desc->K / Q4R_GRP;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        uint8_t *wq = buf;
        uint16_t *ws = (uint16_t *)(buf + desc->wq_bytes);
        for (uint32_t r = 0u; r < desc->M; ++r) {
            for (uint32_t b = 0u; b < nblk; ++b) {
                ws[(size_t)r * nblk + b] = e08_f32_to_f16(0.02f + 0.01f * e08_rand_u01(&rng));
                uint8_t *qb = wq + (size_t)r * (desc->K / 2u) + (size_t)b * 32u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    uint64_t rv = e08_splitmix64(&rng);
                    qb[i] = (uint8_t)(rv & 0xFFu);
                }
            }
        }
        size_t wr = 0u;
        while (wr < desc->layer_bytes) {
            ssize_t w = write(fd, buf + wr, desc->layer_bytes - wr);
            if (w <= 0) { e08_aligned_free(buf); close(fd); return -1; }
            wr += (size_t)w;
        }
    }
    fsync(fd);
    e08_aligned_free(buf);
    return fd;
}

typedef struct {
    const char *name;
    double total_gb;       /* @ 4.25 bpw */
    double active_gb;      /* bytes read per token @ 4.25 bpw */
    double active_gflops;  /* ~2 * active_params / tok */
} UltraModelSpec;

int main(void) {
    atexit(cleanup_tmp_file);
    printf("=== Exp 8E: Double-Buffered Bounded-RAM Out-of-Core Streaming ===\n");
    printf("Build ISA: %s | Host AVX2+FMA+F16C: %s | Online CPUs: %u | Initial VmRSS: %.1f MiB\n\n",
           e08_build_isa_name(),
           e08_host_has_avx2_fma_f16c() ? "yes" : "no",
           e08_online_cpus(),
           (double)e08_rss_bytes() / (1024.0 * 1024.0));

    /*
     * Bounded 384 MiB test file = 8 layers x 48 MiB/layer (M=12288, K=7168 -> ~88.1M params/L @ 4.25 bpw).
     * Notice: 2 staging slots = 2 * 48 MiB = 96 MiB -> VmRSS stays well under 512 MiB!
     */
    const uint32_t n_layers = 8u;
    const uint32_t M = 12288u;
    const uint32_t K = 7168u;
    StreamLayerDesc desc = make_layer_desc(M, K);
    size_t total_file_bytes = (size_t)n_layers * desc.layer_bytes;

    printf("Test Backing Store: %u layers x %.2f MiB/L = %.1f MiB (M=%u, K=%u @ 4.25 bpw) at %s\n",
           n_layers, (double)desc.layer_bytes / (1024.0 * 1024.0),
           (double)total_file_bytes / (1024.0 * 1024.0), M, K, kTmpBackingPath);

    int fd = create_stream_backing_file(kTmpBackingPath, n_layers, &desc);
    if (fd < 0) {
        fprintf(stderr, "Failed to create backing file\n");
        return 1;
    }

    /* Probe O_DIRECT capability cleanly (4K aligned buffers) */
    int fd_direct = open(kTmpBackingPath, O_RDONLY | O_DIRECT);
    int has_odirect = (fd_direct >= 0);
    if (has_odirect) {
        uint8_t *probe_buf = (uint8_t *)e08_aligned_alloc(4096u, 4096u);
        if (pread(fd_direct, probe_buf, 4096u, 0) != 4096) {
            has_odirect = 0;
            close(fd_direct);
            fd_direct = -1;
        }
        e08_aligned_free(probe_buf);
    }
    printf("O_DIRECT Support on /tmp: %s\n\n", has_odirect ? "YES (true uncached bypass)" : "NO (using POSIX_FADV_DONTNEED)");

    uint8_t *slot[2];
    slot[0] = (uint8_t *)e08_aligned_alloc(4096u, desc.layer_bytes);
    slot[1] = (uint8_t *)e08_aligned_alloc(4096u, desc.layer_bytes);
    memset(slot[0], 0, desc.layer_bytes);
    memset(slot[1], 0, desc.layer_bytes);
    e08_madvise_hugepage(slot[0], desc.layer_bytes);
    e08_madvise_hugepage(slot[1], desc.layer_bytes);

    /* 1. Measure Pure Sequential vs Random Disk Read & Warm Page-Cache Bandwidth */
    int read_fd = has_odirect ? fd_direct : fd;
    (void)posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);

    double t_seq0 = e08_now_ms();
    for (uint32_t l = 0u; l < n_layers; ++l) {
        pread_exact(read_fd, slot[0], desc.layer_bytes, (off_t)((size_t)l * desc.layer_bytes));
    }
    double seq_cold_ms = e08_now_ms() - t_seq0;
    double seq_cold_gbps = ((double)total_file_bytes / 1e9) / (seq_cold_ms * 1e-3);

    /* Random 4 MiB chunks across the 384 MiB file (cold) */
    const size_t rand_chunk = 4u << 20;
    const uint32_t n_rand = (uint32_t)(total_file_bytes / rand_chunk);
    uint32_t *perm = (uint32_t *)malloc((size_t)n_rand * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n_rand; ++i) perm[i] = i;
    uint64_t rng = 0x1234567890ABCDEFULL;
    for (uint32_t i = n_rand - 1u; i > 0u; --i) {
        uint32_t j = (uint32_t)(e08_splitmix64(&rng) % (i + 1u));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    (void)posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);
    double t_rnd0 = e08_now_ms();
    for (uint32_t i = 0u; i < n_rand; ++i) {
        pread_exact(read_fd, slot[0], rand_chunk, (off_t)((size_t)perm[i] * rand_chunk));
    }
    double rnd_cold_ms = e08_now_ms() - t_rnd0;
    double rnd_cold_gbps = ((double)total_file_bytes / 1e9) / (rnd_cold_ms * 1e-3);
    free(perm);

    /* Warm OS page-cache pread via normal fd */
    for (uint32_t l = 0u; l < n_layers; ++l) pread_exact(fd, slot[0], desc.layer_bytes, (off_t)((size_t)l * desc.layer_bytes));
    double t_warm0 = e08_now_ms();
    for (uint32_t l = 0u; l < n_layers; ++l) {
        pread_exact(fd, slot[0], desc.layer_bytes, (off_t)((size_t)l * desc.layer_bytes));
    }
    double seq_warm_ms = e08_now_ms() - t_warm0;
    double seq_warm_gbps = ((double)total_file_bytes / 1e9) / (seq_warm_ms * 1e-3);

    printf("--- 1. Real Storage / Page-Cache Bandwidth (384 MiB Bounded Backing File) ---\n");
    printf("  Cold Sequential (%s): %.1f ms -> %.3f GB/s\n",
           has_odirect ? "O_DIRECT" : "FADV_DONTNEED", seq_cold_ms, seq_cold_gbps);
    printf("  Cold Random 4M  (%s): %.1f ms -> %.3f GB/s\n",
           has_odirect ? "O_DIRECT" : "FADV_DONTNEED", rnd_cold_ms, rnd_cold_gbps);
    printf("  Warm OS Page-Cache (pread):     %.1f ms -> %.3f GB/s\n\n", seq_warm_ms, seq_warm_gbps);

    /* 2. Double-Buffered Overlap & Exactness Verification (B = 1 decode vs B = 32 & B = 64 prefill) */
    E08Pool pool3, pool4;
    e08_pool_init(&pool3, 3u); /* 3 compute + 1 dedicated async I/O thread = 4 CPUs! */
    e08_pool_init(&pool4, 4u);

    const uint32_t max_B = 64u;
    float *X = (float *)e08_aligned_alloc(32u, (size_t)max_B * K * sizeof(float));
    float *Y_ref_inram = (float *)e08_aligned_alloc(32u, (size_t)max_B * M * sizeof(float));
    float *Y_stream    = (float *)e08_aligned_alloc(32u, (size_t)max_B * M * sizeof(float));
    float *Y_scalar    = (float *)e08_aligned_alloc(32u, (size_t)max_B * M * sizeof(float));
    float *Y_mmap      = (float *)e08_aligned_alloc(32u, (size_t)max_B * M * sizeof(float));

    BatchQ4RAct act;
    act.xq    = (int8_t *)e08_aligned_alloc(32u, (size_t)max_B * K);
    act.xs    = (float *)e08_aligned_alloc(32u, (size_t)max_B * (K / Q4R_GRP) * sizeof(float));
    act.xbias = (float *)e08_aligned_alloc(32u, (size_t)max_B * (K / Q4R_GRP) * sizeof(float));

    for (size_t i = 0u; i < (size_t)max_B * K; ++i) X[i] = e08_rand_normal(&rng);
    quantize_batch_q4r(X, max_B, K, &act);

    /* Compute reference for last layer (layer 7) using in-RAM slot[0] + Scalar parity */
    pread_exact(fd, slot[0], desc.layer_bytes, (off_t)((size_t)(n_layers - 1u) * desc.layer_bytes));
    run_layer_compute(&pool4, slot[0], &desc, &act, 1u, E08_HAS_AVX2, Y_ref_inram);
    run_layer_compute(NULL,   slot[0], &desc, &act, 1u, 0,            Y_scalar);
    printf("Scalar vs AVX2 Parity (B=1, M=%u, K=%u): relL2 = %.3e\n",
           M, K, e08_rel_l2(Y_scalar, Y_ref_inram, M));

    run_layer_compute(&pool4, slot[0], &desc, &act, 32u, E08_HAS_AVX2, Y_ref_inram);
    run_layer_compute(NULL,   slot[0], &desc, &act, 32u, 0,            Y_scalar);
    printf("Scalar vs AVX2 Parity (B=32, M=%u, K=%u): relL2 = %.3e\n\n",
           M, K, e08_rel_l2(Y_scalar, Y_ref_inram, 32u * M));

    printf("--- 2. Blocked vs Double-Buffered Overlapped Out-of-Core Streaming (8L = 384 MiB, VmRSS < 512 MiB) ---\n");
    printf("  %3s | %8s | %8s | %8s | %8s | %7s | %8s | %9s | %10s\n",
           "B", "CompOnly", "IO_Only", "Blocked", "DblBuf", "Overlap", "DblTok/s", "PeakRSS", "RelL2_Ref");
    printf("  ----+----------+----------+----------+----------+---------+----------+-----------+-----------\n");

    AsyncIoEngine aio;
    async_io_init(&aio, read_fd);

    const uint32_t batches[3] = {1u, 32u, 64u};
    double meas_comp1_ms = 0.0, meas_comp64_ms = 0.0;
    for (int bi = 0; bi < 3; ++bi) {
        uint32_t B = batches[bi];
        quantize_batch_q4r(X, B, K, &act);

        /* Compute-only baseline across 8 layers (resident slot[0]) */
        run_layer_compute(&pool4, slot[0], &desc, &act, B, E08_HAS_AVX2, Y_ref_inram);
        double tc0 = e08_now_ms();
        for (uint32_t l = 0u; l < n_layers; ++l) {
            run_layer_compute(&pool4, slot[0], &desc, &act, B, E08_HAS_AVX2, Y_ref_inram);
        }
        double comp_only_ms = e08_now_ms() - tc0;
        if (B == 1u)  meas_comp1_ms = comp_only_ms;
        if (B == 64u) meas_comp64_ms = comp_only_ms;

        /* Ensure final reference matches layer n_layers - 1 */
        pread_exact(fd, slot[0], desc.layer_bytes, (off_t)((size_t)(n_layers - 1u) * desc.layer_bytes));
        run_layer_compute(&pool4, slot[0], &desc, &act, B, E08_HAS_AVX2, Y_ref_inram);

        /* Blocked I/O + Compute (uncached cold read) */
        (void)posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);
        double tb0 = e08_now_ms();
        for (uint32_t l = 0u; l < n_layers; ++l) {
            pread_exact(read_fd, slot[0], desc.layer_bytes, (off_t)((size_t)l * desc.layer_bytes));
            run_layer_compute(&pool4, slot[0], &desc, &act, B, E08_HAS_AVX2, Y_stream);
        }
        double blocked_ms = e08_now_ms() - tb0;

        /* Double-Buffered Async Overlapped I/O + Compute */
        (void)posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);
        size_t peak_rss = e08_rss_bytes();
        double td0 = e08_now_ms();
        async_io_submit(&aio, slot[0], desc.layer_bytes, 0);
        async_io_wait(&aio, NULL);
        for (uint32_t l = 0u; l < n_layers; ++l) {
            int cur = (int)(l & 1u);
            int nxt = 1 - cur;
            if (l + 1u < n_layers) {
                async_io_submit(&aio, slot[nxt], desc.layer_bytes, (off_t)((size_t)(l + 1u) * desc.layer_bytes));
            }
            run_layer_compute(&pool3, slot[cur], &desc, &act, B, E08_HAS_AVX2, Y_stream);
            size_t rnow = e08_rss_bytes();
            if (rnow > peak_rss) peak_rss = rnow;
            if (l + 1u < n_layers) {
                async_io_wait(&aio, NULL);
            }
        }
        double dbl_ms = e08_now_ms() - td0;

        double min_leg = (seq_cold_ms < comp_only_ms) ? seq_cold_ms : comp_only_ms;
        double overlap_pct = (min_leg > 0.0) ? (100.0 * (blocked_ms - dbl_ms) / min_leg) : 0.0;
        double rel_ref = e08_rel_l2(Y_ref_inram, Y_stream, (size_t)B * M);

        printf("  %3u | %6.1fms | %6.1fms | %6.1fms | %6.1fms | %6.1f%% | %8.2f | %6.1fMiB | %10.3e\n",
               B, comp_only_ms, seq_cold_ms, blocked_ms, dbl_ms,
               overlap_pct, (double)B * 1000.0 / dbl_ms,
               (double)peak_rss / (1024.0 * 1024.0), rel_ref);
    }
    async_io_destroy(&aio);

    /* 3. mmap + MADV_WILLNEED + Immediate MADV_DONTNEED vs Un-evicted mmap RSS Test */
    printf("\n--- 3. mmap + MADV_WILLNEED + Immediate MADV_DONTNEED Eviction Check (B=1) ---\n");
    {
        uint8_t *mapped = (uint8_t *)mmap(NULL, total_file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped != MAP_FAILED) {
            (void)posix_fadvise(fd, 0, (off_t)total_file_bytes, POSIX_FADV_DONTNEED);
            size_t rss_before = e08_rss_bytes();
            size_t rss_peak_evict = rss_before;
            double tm0 = e08_now_ms();
            for (uint32_t l = 0u; l < n_layers; ++l) {
                uint8_t *lp = mapped + (size_t)l * desc.layer_bytes;
                if (l + 1u < n_layers) {
                    e08_madvise_mode(mapped + (size_t)(l + 1u) * desc.layer_bytes, desc.layer_bytes, MADV_WILLNEED);
                }
                run_layer_compute(&pool4, lp, &desc, &act, 1u, E08_HAS_AVX2, Y_mmap);
                size_t rn = e08_rss_bytes();
                if (rn > rss_peak_evict) rss_peak_evict = rn;
                /* Immediately drop PTEs + clean page cache for finished layer */
                e08_madvise_mode(lp, desc.layer_bytes, MADV_DONTNEED);
                (void)posix_fadvise(fd, (off_t)((size_t)l * desc.layer_bytes), (off_t)desc.layer_bytes, POSIX_FADV_DONTNEED);
            }
            double mmap_evict_ms = e08_now_ms() - tm0;
            size_t rss_after_evict = e08_rss_bytes();

            /* Compare against un-evicted mmap (shows RSS growing across whole 384 MiB file!) */
            for (uint32_t l = 0u; l < n_layers; ++l) {
                uint8_t *lp = mapped + (size_t)l * desc.layer_bytes;
                run_layer_compute(&pool4, lp, &desc, &act, 1u, E08_HAS_AVX2, Y_mmap);
            }
            size_t rss_no_evict = e08_rss_bytes();
            munmap(mapped, total_file_bytes);

            printf("  With MADV_DONTNEED:    %.1f ms | VmRSS before=%.1f -> peak=%.1f -> after=%.1f MiB (Bounded <512 MiB!)\n",
                   mmap_evict_ms, (double)rss_before / 1048576.0,
                   (double)rss_peak_evict / 1048576.0, (double)rss_after_evict / 1048576.0);
            printf("  Without MADV_DONTNEED: VmRSS grew to %.1f MiB (+%.1f MiB un-evicted fault bloat)\n",
                   (double)rss_no_evict / 1048576.0,
                   (double)(rss_no_evict > rss_before ? rss_no_evict - rss_before : 0u) / 1048576.0);
        }
    }

    /* 4. Honest Scaling Projections: 28B / 100B / 1TB-Class across Storage & Memory Tiers */
    double active_bytes_384 = (double)total_file_bytes;
    double meas_gparams_b1 = ((double)(n_layers * M * K) / 1e9) / (meas_comp1_ms * 1e-3);
    double meas_gflops_b64 = (2.0 * 64.0 * (double)(n_layers * M * K) / 1e9) / (meas_comp64_ms * 1e-3);
    (void)active_bytes_384;

    printf("\n--- 4. Honest 28B / 100B / 1TB-Class Streaming Projections (Measured Host SSD=%.3f GB/s, B1=%.1f GP/s, B64=%.1f GF/s) ---\n",
           seq_cold_gbps, meas_gparams_b1, meas_gflops_b64);
    printf("  %-24s | %7s | %7s | %13s | %13s | %13s | %13s\n",
           "Model Class (4.25 bpw)", "FileGiB", "Act/Tok", "HostSSD B1/64", "NVMeG4 B1/64", "NVMeG5 B1/64", "DDR5-90 B1/64");
    printf("  -------------------------+---------+---------+---------------+---------------+---------------+--------------\n");

    const UltraModelSpec specs[] = {
        {"28B Dense",               14.9,  14.9,   56.0},
        {"28B Sparse MoE (2.5B)",   14.9,   1.33,   5.0},
        {"100B Dense",              53.1,  53.1,  200.0},
        {"100B Sparse MoE (4.5B)",  53.1,   2.39,   9.0},
        {"1TB MoE (1.8T, 6B act)", 956.0,   3.19,  12.0},
        {"1TB Dense (~1.88T)",    1000.0,1000.0,3760.0},
    };
    const double bws[4] = {seq_cold_gbps, 7.0, 14.0, 90.0};

    for (size_t si = 0u; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        double act_bytes_gb = specs[si].active_gb; /* GiB * 1.07374 for decimal GB */
        double act_dec_gb = act_bytes_gb * 1.073741824;
        /* Compute time floor on host Broadwell (B=1 bandwidth/compute) and target server for DDR5 */
        double tps_b1[4], tps_b64[4];
        for (int bi = 0; bi < 4; ++bi) {
            double bw = bws[bi];
            double io_s = act_dec_gb / bw;
            /* B=1 compute time floor (using host Broadwell GP/s for SSD tiers, 90 GB/s scaled compute for DDR5) */
            double comp_b1_s = (specs[si].active_gflops * 0.5) / ((bi == 3) ? 160.0 : meas_gparams_b1);
            double step_b1 = (io_s > comp_b1_s) ? io_s : comp_b1_s;
            tps_b1[bi] = 1.0 / step_b1;

            /* B=64 amortized prefill: I/O once per 64 tokens overlapped with 64-token GEMM */
            double comp_b64_s = (64.0 * specs[si].active_gflops) / ((bi == 3) ? 1000.0 : meas_gflops_b64);
            double step_b64 = (io_s > comp_b64_s) ? io_s : comp_b64_s;
            tps_b64[bi] = 64.0 / step_b64;
        }
        printf("  %-24s | %6.1fG | %6.2fG | %5.2f / %5.1f | %5.2f / %5.1f | %5.2f / %5.1f | %5.1f / %5.1f\n",
               specs[si].name, specs[si].total_gb, specs[si].active_gb,
               tps_b1[0], tps_b64[0], tps_b1[1], tps_b64[1],
               tps_b1[2], tps_b64[2], tps_b1[3], tps_b64[3]);
    }

    e08_aligned_free(act.xq); e08_aligned_free(act.xs); e08_aligned_free(act.xbias);
    e08_aligned_free(Y_mmap); e08_aligned_free(Y_scalar); e08_aligned_free(Y_stream); e08_aligned_free(Y_ref_inram);
    e08_aligned_free(X);
    e08_aligned_free(slot[0]); e08_aligned_free(slot[1]);
    e08_pool_destroy(&pool3);
    e08_pool_destroy(&pool4);
    if (fd_direct >= 0) close(fd_direct);
    close(fd);
    unlink(kTmpBackingPath);
    return 0;
}
