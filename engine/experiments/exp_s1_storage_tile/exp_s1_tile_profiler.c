/*
 * Exp S1 (Step 0): Universal Storage Tile Profiler (B_opt Benchmark)
 *
 * Portable pure-C11 storage tile profiler measuring O_DIRECT + pread()
 * performance across tile sizes (4 KiB .. 2 MiB), access patterns (SEQ vs RAND),
 * queue depths (QD = 1..32 via persistent pthread pool), and CPU interference
 * modes (Idle CPU vs concurrent AVX2 FMA + q4_repack load).
 *
 * Build (x86-64 AVX2/FMA):
 *   gcc -std=c11 -O3 -mavx2 -mfma -Wall -Wextra -Werror -pthread \
 *       exp_s1_tile_profiler.c -o exp_s1_tile_profiler -lm
 *
 * Build (portable scalar):
 *   gcc -std=c11 -O3 -Wall -Wextra -Werror -pthread \
 *       exp_s1_tile_profiler.c -o exp_s1_tile_profiler_scalar -lm
 */

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#  endif
#endif

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <pthread.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <time.h>
#  include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#  define S1_HAS_AVX2_FMA 1
#else
#  define S1_HAS_AVX2_FMA 0
#endif

/* ============================================================================
 * 1. Clean OS Abstraction Layer (POSIX O_DIRECT + pread + fadvise fallback)
 * ========================================================================== */

typedef enum {
    S1_BYPASS_NONE = 0,
    S1_BYPASS_O_DIRECT = 1,
    S1_BYPASS_F_NOCACHE = 2,
    S1_BYPASS_FADVISE_DONTNEED = 3
} S1CacheBypassMode;

typedef struct {
    int               fd;
    S1CacheBypassMode bypass_mode;
    uint64_t          size_bytes;
    size_t            align_bytes;
    char              path[512];
} S1OsFile;

static const char *s1_bypass_mode_str(S1CacheBypassMode m)
{
    switch (m) {
        case S1_BYPASS_O_DIRECT:         return "O_DIRECT";
        case S1_BYPASS_F_NOCACHE:        return "F_NOCACHE (macOS)";
        case S1_BYPASS_FADVISE_DONTNEED: return "posix_fadvise(POSIX_FADV_DONTNEED) fallback";
        default:                         return "NONE";
    }
}

static inline uint64_t s1_os_monotonic_ns(void)
{
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    uint64_t q = (uint64_t)cnt.QuadPart;
    uint64_t f = (uint64_t)freq.QuadPart;
    return (q / f) * 1000000000ULL + ((q % f) * 1000000000ULL) / f;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline void *s1_os_aligned_alloc(size_t alignment, size_t size)
{
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (size == 0) size = alignment;
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    size_t padded = (size + alignment - 1u) & ~(alignment - 1u);
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, padded) != 0) return NULL;
    return ptr;
#endif
}

static inline void s1_os_aligned_free(void *ptr)
{
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static uint32_t s1_os_cpu_count(void)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (uint32_t)si.dwNumberOfProcessors : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (uint32_t)n : 1u;
#endif
}

static size_t s1_os_page_size(void)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize > 0 ? (size_t)si.dwPageSize : 4096u;
#else
    long p = sysconf(_SC_PAGESIZE);
    return (p > 0) ? (size_t)p : 4096u;
#endif
}

static int s1_os_drop_file_cache(int fd, uint64_t offset, uint64_t len)
{
#if defined(__linux__)
    return posix_fadvise(fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)offset; (void)len;
    return 0;
#endif
}

static int s1_os_open_direct(S1OsFile *out, const char *path, size_t align_bytes)
{
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    out->align_bytes = align_bytes ? align_bytes : 4096u;
    snprintf(out->path, sizeof(out->path), "%s", path);

#if defined(_WIN32)
    (void)path;
    return -1;
#else
    int fd = -1;
#  if defined(O_DIRECT)
    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        out->fd = fd;
        out->bypass_mode = S1_BYPASS_O_DIRECT;
    } else {
        int saved_err = errno;
        fprintf(stderr, "[OS] O_DIRECT open('%s') failed (errno=%d: %s); "
                        "falling back to O_RDONLY + posix_fadvise(POSIX_FADV_DONTNEED)\n",
                path, saved_err, strerror(saved_err));
        fd = open(path, O_RDONLY);
        if (fd < 0) return -1;
        out->fd = fd;
        out->bypass_mode = S1_BYPASS_FADVISE_DONTNEED;
    }
#  elif defined(__APPLE__) && defined(F_NOCACHE)
    fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    if (fcntl(fd, F_NOCACHE, 1) == 0) {
        fcntl(fd, F_RDAHEAD, 0);
        out->bypass_mode = S1_BYPASS_F_NOCACHE;
    } else {
        out->bypass_mode = S1_BYPASS_FADVISE_DONTNEED;
    }
    out->fd = fd;
#  else
    fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    out->fd = fd;
    out->bypass_mode = S1_BYPASS_FADVISE_DONTNEED;
#  endif

    struct stat st;
    if (fstat(out->fd, &st) != 0) {
        close(out->fd);
        out->fd = -1;
        return -1;
    }
    out->size_bytes = (uint64_t)st.st_size;

    if (out->bypass_mode == S1_BYPASS_FADVISE_DONTNEED) {
        s1_os_drop_file_cache(out->fd, 0, out->size_bytes);
    }
    return 0;
#endif
}

static void s1_os_close(S1OsFile *f)
{
    if (!f) return;
#if !defined(_WIN32)
    if (f->fd >= 0) {
        close(f->fd);
        f->fd = -1;
    }
#endif
}

static ssize_t s1_os_pread_exact(const S1OsFile *f, void *buf, size_t len, uint64_t offset)
{
#if defined(_WIN32)
    (void)f; (void)buf; (void)len; (void)offset;
    return -1;
#else
    size_t done = 0;
    uint8_t *dst = (uint8_t *)buf;
    while (done < len) {
        ssize_t r = pread(f->fd, dst + done, len - done, (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    if (f->bypass_mode == S1_BYPASS_FADVISE_DONTNEED && done > 0) {
        s1_os_drop_file_cache(f->fd, offset, done);
    }
    return (ssize_t)done;
#endif
}

/* Create a non-sparse deterministic pseudo-random backing file so neither ext4
 * unwritten extents nor Hyper-V dynamic VHDX zero-block elision can cheat. */
static int s1_os_create_backing_file(const char *path, uint64_t size_bytes)
{
#if defined(_WIN32)
    (void)path; (void)size_bytes;
    return -1;
#else
    const size_t chunk = 4u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)s1_os_aligned_alloc(4096u, chunk);
    if (!buf) return -1;

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        s1_os_aligned_free(buf);
        return -1;
    }

    uint64_t state = 0x9e3779b97f4a7c15ULL;
    uint64_t written = 0;
    while (written < size_bytes) {
        size_t to_write = chunk;
        if (size_bytes - written < to_write) {
            to_write = (size_t)(size_bytes - written);
        }
        uint64_t *p64 = (uint64_t *)buf;
        size_t n64 = to_write / sizeof(uint64_t);
        for (size_t i = 0; i < n64; i++) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            p64[i] = state * 0x2545F4914F6CDD1DULL;
        }
        size_t off = 0;
        while (off < to_write) {
            ssize_t w = write(fd, buf + off, to_write - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                close(fd);
                s1_os_aligned_free(buf);
                return -1;
            }
            off += (size_t)w;
        }
        written += to_write;
    }

    if (fsync(fd) != 0) {
        fprintf(stderr, "[WARN] fsync('%s') failed: %s\n", path, strerror(errno));
    }
    s1_os_drop_file_cache(fd, 0, size_bytes);
    close(fd);
    s1_os_aligned_free(buf);
    return 0;
#endif
}

/* Probe Linux page cache residency via mincore() without touching/faulting pages. */
static int s1_os_check_page_cache(const char *path,
                                  uint64_t size_bytes,
                                  uint64_t *out_resident_pages,
                                  uint64_t *out_total_pages)
{
    *out_resident_pages = 0;
    *out_total_pages = 0;
#if defined(__linux__)
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t page_sz = s1_os_page_size();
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
        *out_resident_pages = res;
        *out_total_pages = n_pages;
    }
    free(vec);
    munmap(map, (size_t)size_bytes);
    close(fd);
    return rc;
#else
    (void)path; (void)size_bytes;
    return -1;
#endif
}

/* ============================================================================
 * 2. Reusable SIMD Compute Load (AVX2 FMA + q4_repack, inline & background)
 * ========================================================================== */

#define S1_SIMD_BLOCK_ELEMS  256u
#define S1_SIMD_N_BLOCKS     1024u /* 1024 * 128 B = 128 KiB Q4 + 4 KiB scales -> L2-resident */

typedef struct {
    uint8_t *q4_weights;   /* S1_SIMD_N_BLOCKS * (S1_SIMD_BLOCK_ELEMS / 2) bytes */
    float   *scales;       /* S1_SIMD_N_BLOCKS floats */
    float   *acts;         /* S1_SIMD_BLOCK_ELEMS floats */
    float   *repack_tmp;   /* S1_SIMD_BLOCK_ELEMS floats (for q4_repack staging) */
    uint64_t flops_done;
    uint64_t blocks_done;
    volatile float sink;
} S1SimdWorkspace;

static int s1_simd_workspace_init(S1SimdWorkspace *ws, uint32_t seed)
{
    memset(ws, 0, sizeof(*ws));
    size_t q4_bytes = (size_t)S1_SIMD_N_BLOCKS * (S1_SIMD_BLOCK_ELEMS / 2u);
    ws->q4_weights = (uint8_t *)s1_os_aligned_alloc(64u, q4_bytes);
    ws->scales     = (float *)s1_os_aligned_alloc(64u, (size_t)S1_SIMD_N_BLOCKS * sizeof(float));
    ws->acts       = (float *)s1_os_aligned_alloc(64u, (size_t)S1_SIMD_BLOCK_ELEMS * sizeof(float));
    ws->repack_tmp = (float *)s1_os_aligned_alloc(64u, (size_t)S1_SIMD_BLOCK_ELEMS * sizeof(float));
    if (!ws->q4_weights || !ws->scales || !ws->acts || !ws->repack_tmp) {
        s1_os_aligned_free(ws->q4_weights);
        s1_os_aligned_free(ws->scales);
        s1_os_aligned_free(ws->acts);
        s1_os_aligned_free(ws->repack_tmp);
        return -1;
    }

    uint64_t st = 0x123456789abcdef0ULL ^ ((uint64_t)seed * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < q4_bytes; i++) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        ws->q4_weights[i] = (uint8_t)(st & 0xffu);
    }
    for (size_t i = 0; i < S1_SIMD_N_BLOCKS; i++) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        ws->scales[i] = 0.001f * (float)((int)(st & 31u) + 1);
    }
    for (size_t i = 0; i < S1_SIMD_BLOCK_ELEMS; i++) {
        ws->acts[i] = 0.05f * (float)((int)(i & 15u) - 8);
    }
    return 0;
}

static void s1_simd_workspace_free(S1SimdWorkspace *ws)
{
    if (!ws) return;
    s1_os_aligned_free(ws->q4_weights);
    s1_os_aligned_free(ws->scales);
    s1_os_aligned_free(ws->acts);
    s1_os_aligned_free(ws->repack_tmp);
    memset(ws, 0, sizeof(*ws));
}

/* Reusable q4_repack + AVX2 FMA step (1 full sweep over S1_SIMD_N_BLOCKS). */
static void s1_simd_run_q4_repack_fma_step(S1SimdWorkspace *ws)
{
    const float *acts = ws->acts;
    const uint8_t *q4 = ws->q4_weights;
    const float *scales = ws->scales;
    float *repack = ws->repack_tmp;
    float total_acc = 0.0f;

#if S1_HAS_AVX2_FMA
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    const __m256  v_bias  = _mm256_set1_ps(-8.0f);

    for (uint32_t b = 0; b < S1_SIMD_N_BLOCKS; b++) {
        const uint8_t *bp = q4 + (size_t)b * (S1_SIMD_BLOCK_ELEMS / 2u);
        const __m256 v_scale = _mm256_set1_ps(scales[b]);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        /* 256 elements = 128 bytes per block -> 16 iterations of 8 bytes (16 nibbles) */
        for (uint32_t k = 0; k < S1_SIMD_BLOCK_ELEMS; k += 16u) {
            /* Load 8 packed bytes -> 8 low nibbles + 8 high nibbles */
            uint64_t raw8;
            memcpy(&raw8, bp + (k >> 1), sizeof(raw8));
            __m128i v_bytes = _mm_cvtsi64_si128((long long)raw8);
            __m256i v_i32   = _mm256_cvtepu8_epi32(v_bytes);

            __m256i v_lo_i  = _mm256_and_si256(v_i32, mask_lo);
            __m256i v_hi_i  = _mm256_and_si256(_mm256_srli_epi32(v_i32, 4), mask_lo);

            __m256 w_lo = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(v_lo_i), v_bias), v_scale);
            __m256 w_hi = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(v_hi_i), v_bias), v_scale);

            /* Store repacked FP32 tile (exercises q4_repack write path) */
            _mm256_store_ps(repack + k, w_lo);
            _mm256_store_ps(repack + k + 8u, w_hi);

            /* FMA dot-product against activations */
            __m256 a0 = _mm256_load_ps(acts + k);
            __m256 a1 = _mm256_load_ps(acts + k + 8u);
            acc0 = _mm256_fmadd_ps(w_lo, a0, acc0);
            acc1 = _mm256_fmadd_ps(w_hi, a1, acc1);
        }

        __m256 sum = _mm256_add_ps(acc0, acc1);
        __m128 hi  = _mm256_extractf128_ps(sum, 1);
        __m128 lo  = _mm256_castps256_ps128(sum);
        __m128 s4  = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        total_acc += _mm_cvtss_f32(s4);
    }
#else
    for (uint32_t b = 0; b < S1_SIMD_N_BLOCKS; b++) {
        const uint8_t *bp = q4 + (size_t)b * (S1_SIMD_BLOCK_ELEMS / 2u);
        const float sc = scales[b];
        float acc = 0.0f;
        for (uint32_t k = 0; k < S1_SIMD_BLOCK_ELEMS; k += 2u) {
            uint8_t byte = bp[k >> 1];
            float w0 = ((float)(int)(byte & 0x0Fu) - 8.0f) * sc;
            float w1 = ((float)(int)(byte >> 4) - 8.0f) * sc;
            repack[k]      = w0;
            repack[k + 1u] = w1;
            acc += w0 * acts[k] + w1 * acts[k + 1u];
        }
        total_acc += acc;
    }
#endif

    /* Dequant (add + mul = 2 ops/elem) + FMA (mul + add = 2 ops/elem) = 4 FLOPs/elem */
    ws->sink = total_acc + repack[0] * 1e-6f;
    ws->blocks_done += S1_SIMD_N_BLOCKS;
    ws->flops_done  += (uint64_t)S1_SIMD_N_BLOCKS * (uint64_t)S1_SIMD_BLOCK_ELEMS * 4ULL;
}

typedef struct {
    uint32_t        max_threads;
    uint32_t        active_threads;
    volatile int    running;
    volatile int    shutdown;
    pthread_t      *threads;
    S1SimdWorkspace *workspaces;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
} S1SimdPool;

typedef struct {
    S1SimdPool *pool;
    uint32_t    tid;
} S1SimdThreadArg;

static S1SimdThreadArg g_simd_args[64];

static void *s1_simd_worker_fn(void *arg)
{
    S1SimdThreadArg *a = (S1SimdThreadArg *)arg;
    S1SimdPool *p = a->pool;
    uint32_t tid = a->tid;
    S1SimdWorkspace *ws = &p->workspaces[tid];

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && (!p->running || tid >= p->active_threads)) {
            pthread_cond_wait(&p->cv, &p->mu);
        }
        int do_shutdown = p->shutdown;
        pthread_mutex_unlock(&p->mu);

        if (do_shutdown) break;

        while (__atomic_load_n(&p->running, __ATOMIC_ACQUIRE) &&
               tid < __atomic_load_n(&p->active_threads, __ATOMIC_ACQUIRE)) {
            s1_simd_run_q4_repack_fma_step(ws);
        }
    }
    return NULL;
}

static int s1_simd_pool_init(S1SimdPool *p, uint32_t max_threads)
{
    memset(p, 0, sizeof(*p));
    if (max_threads > 64u) max_threads = 64u;
    p->max_threads = max_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    p->threads = (pthread_t *)calloc(max_threads, sizeof(pthread_t));
    p->workspaces = (S1SimdWorkspace *)calloc(max_threads, sizeof(S1SimdWorkspace));
    if (!p->threads || !p->workspaces) return -1;

    for (uint32_t i = 0; i < max_threads; i++) {
        if (s1_simd_workspace_init(&p->workspaces[i], i + 1u) != 0) return -1;
        g_simd_args[i].pool = p;
        g_simd_args[i].tid = i;
        if (pthread_create(&p->threads[i], NULL, s1_simd_worker_fn, &g_simd_args[i]) != 0) {
            return -1;
        }
    }
    return 0;
}

static void s1_simd_pool_begin_window(S1SimdPool *p, uint32_t n_threads, uint64_t *flops_start)
{
    if (n_threads > p->max_threads) n_threads = p->max_threads;
    uint64_t sum = 0;
    for (uint32_t i = 0; i < p->max_threads; i++) {
        sum += __atomic_load_n(&p->workspaces[i].flops_done, __ATOMIC_RELAXED);
    }
    *flops_start = sum;

    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->active_threads, n_threads, __ATOMIC_RELEASE);
    __atomic_store_n(&p->running, (n_threads > 0) ? 1 : 0, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

static uint64_t s1_simd_pool_end_window(S1SimdPool *p, uint64_t flops_start)
{
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->running, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->active_threads, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&p->mu);

    uint64_t sum = 0;
    for (uint32_t i = 0; i < p->max_threads; i++) {
        sum += __atomic_load_n(&p->workspaces[i].flops_done, __ATOMIC_RELAXED);
    }
    return (sum >= flops_start) ? (sum - flops_start) : 0ULL;
}

static void s1_simd_pool_destroy(S1SimdPool *p)
{
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    p->running = 0;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);

    for (uint32_t i = 0; i < p->max_threads; i++) {
        pthread_join(p->threads[i], NULL);
        s1_simd_workspace_free(&p->workspaces[i]);
    }
    free(p->threads);
    free(p->workspaces);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
}

/* ============================================================================
 * 3. Storage Worker Pool & Sweep Engine
 * ========================================================================== */

#define S1_MAX_QD              32u
#define S1_MAX_TILE_BYTES      (2u * 1024u * 1024u)
#define S1_LAT_CAP_PER_WORKER  131072u /* 1 MiB/worker -> up to 4.19M exact latencies/cell */

typedef enum {
    S1_PAT_SEQ  = 0,
    S1_PAT_RAND = 1
} S1Pattern;

typedef enum {
    S1_CPU_IDLE = 0,
    S1_CPU_SIMD = 1
} S1CpuMode;

static const char *s1_pattern_str(S1Pattern p)
{
    return (p == S1_PAT_SEQ) ? "SEQ" : "RAND";
}

static const char *s1_cpumode_str(S1CpuMode m)
{
    return (m == S1_CPU_IDLE) ? "IDLE" : "SIMD";
}

static inline uint64_t s1_splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Unbiased fast range reduction [0, n) using 128-bit multiply-high. */
static inline uint64_t s1_fast_range(uint64_t rnd, uint64_t n)
{
    return (uint64_t)(((__uint128_t)rnd * (__uint128_t)n) >> 64);
}

typedef struct {
    uint32_t  tid;
    uint8_t  *buf;
    uint64_t *lat_ns;
    uint32_t  lat_cap;
    uint32_t  lat_count;
    uint64_t  ops_done;
    uint64_t  bytes_done;
    uint64_t  lat_sum_ns;
    uint64_t  checksum;
    uint64_t  rng_state;
    int       io_error;
} S1IoWorker;

typedef struct {
    const S1OsFile *file;
    uint32_t        active_qd;
    size_t          tile_bytes;
    S1Pattern       pattern;
    uint64_t        num_tiles;
    uint64_t        seq_cursor; /* shared atomic tile index for sequential stripe */
    uint64_t        deadline_ns;
    uint64_t        min_ops_per_cell;
    volatile uint64_t total_ops_atomic;
    volatile int    stop_flag;
    uint64_t        epoch;
    uint32_t        workers_ready;
    uint32_t        workers_done;
    int             shutdown;
    pthread_t       threads[S1_MAX_QD];
    S1IoWorker      workers[S1_MAX_QD];
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
} S1IoPool;

typedef struct {
    S1IoPool *pool;
    uint32_t  tid;
} S1IoThreadArg;

static S1IoThreadArg g_io_args[S1_MAX_QD];

static void *s1_io_worker_fn(void *arg)
{
    S1IoThreadArg *a = (S1IoThreadArg *)arg;
    S1IoPool *p = a->pool;
    uint32_t tid = a->tid;
    S1IoWorker *w = &p->workers[tid];
    uint64_t seen_epoch = 0;

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && (p->epoch == seen_epoch || tid >= p->active_qd)) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_epoch = p->epoch;
        size_t tile_bytes = p->tile_bytes;
        S1Pattern pattern = p->pattern;
        uint64_t num_tiles = p->num_tiles;
        uint64_t deadline_ns = p->deadline_ns;
        uint64_t min_ops = p->min_ops_per_cell;
        p->workers_ready++;
        pthread_cond_broadcast(&p->cv_done);
        /* Wait until coordinator releases all active workers together */
        while (!p->shutdown && p->workers_ready < p->active_qd) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        pthread_mutex_unlock(&p->mu);

        if (p->shutdown) break;

        w->ops_done = 0;
        w->bytes_done = 0;
        w->lat_sum_ns = 0;
        w->lat_count = 0;
        w->checksum = 0;
        w->io_error = 0;

        uint64_t rng = w->rng_state;
        const S1OsFile *f = p->file;
        uint8_t *buf = w->buf;

        for (;;) {
            if (__atomic_load_n(&p->stop_flag, __ATOMIC_RELAXED)) break;

            uint64_t now = s1_os_monotonic_ns();
            uint64_t cur_total = __atomic_load_n(&p->total_ops_atomic, __ATOMIC_RELAXED);
            if (now >= deadline_ns && cur_total >= min_ops) {
                __atomic_store_n(&p->stop_flag, 1, __ATOMIC_RELAXED);
                break;
            }

            uint64_t tile_idx;
            if (pattern == S1_PAT_SEQ) {
                tile_idx = __atomic_fetch_add(&p->seq_cursor, 1ULL, __ATOMIC_RELAXED) % num_tiles;
            } else {
                tile_idx = s1_fast_range(s1_splitmix64(&rng), num_tiles);
            }
            uint64_t off = tile_idx * (uint64_t)tile_bytes;

            uint64_t t0 = s1_os_monotonic_ns();
            ssize_t r = s1_os_pread_exact(f, buf, tile_bytes, off);
            uint64_t t1 = s1_os_monotonic_ns();

            if (r != (ssize_t)tile_bytes) {
                w->io_error = errno ? errno : EIO;
                __atomic_store_n(&p->stop_flag, 1, __ATOMIC_RELAXED);
                break;
            }

            uint64_t dt = (t1 >= t0) ? (t1 - t0) : 0ULL;
            if (w->lat_count < w->lat_cap) {
                w->lat_ns[w->lat_count++] = dt;
            }
            w->lat_sum_ns += dt;
            w->ops_done++;
            w->bytes_done += (uint64_t)tile_bytes;
            w->checksum ^= buf[0] ^ buf[tile_bytes - 1u];
            __atomic_fetch_add(&p->total_ops_atomic, 1ULL, __ATOMIC_RELAXED);
        }
        w->rng_state = rng;

        pthread_mutex_lock(&p->mu);
        p->workers_done++;
        pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int s1_io_pool_init(S1IoPool *p, const S1OsFile *file)
{
    memset(p, 0, sizeof(*p));
    p->file = file;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    for (uint32_t i = 0; i < S1_MAX_QD; i++) {
        S1IoWorker *w = &p->workers[i];
        w->tid = i;
        w->buf = (uint8_t *)s1_os_aligned_alloc(4096u, S1_MAX_TILE_BYTES);
        w->lat_cap = S1_LAT_CAP_PER_WORKER;
        w->lat_ns = (uint64_t *)malloc((size_t)w->lat_cap * sizeof(uint64_t));
        if (!w->buf || !w->lat_ns) return -1;
        /* Pre-fault physical memory pages before any timed cell */
        memset(w->buf, 0xA5, S1_MAX_TILE_BYTES);
        memset(w->lat_ns, 0, (size_t)w->lat_cap * sizeof(uint64_t));
        w->rng_state = 0x517cc1b727220a95ULL ^ ((uint64_t)(i + 1u) * 0x9e3779b97f4a7c15ULL);

        g_io_args[i].pool = p;
        g_io_args[i].tid = i;
        if (pthread_create(&p->threads[i], NULL, s1_io_worker_fn, &g_io_args[i]) != 0) {
            return -1;
        }
    }
    return 0;
}

static void s1_io_pool_destroy(S1IoPool *p)
{
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    for (uint32_t i = 0; i < S1_MAX_QD; i++) {
        pthread_join(p->threads[i], NULL);
        s1_os_aligned_free(p->workers[i].buf);
        free(p->workers[i].lat_ns);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

typedef struct {
    S1CpuMode cpu_mode;
    S1Pattern pattern;
    size_t    tile_bytes;
    uint32_t  qd;
    uint32_t  simd_threads;
    uint64_t  total_ops;
    uint64_t  total_bytes;
    double    wall_sec;
    double    mb_per_sec;   /* 1 MB = 10^6 bytes */
    double    mib_per_sec;  /* 1 MiB = 2^20 bytes */
    double    gb_per_sec;   /* 1 GB = 10^9 bytes */
    double    iops;
    double    lat_mean_us;
    double    lat_p50_us;
    double    lat_p95_us;
    double    lat_p99_us;
    double    simd_gflops;
    double    pct_peak_seq_mode;
    double    pct_peak_seq_idle;
} S1CellResult;

static int s1_run_cell(S1IoPool *io_pool,
                       S1SimdPool *simd_pool,
                       uint32_t n_cpus,
                       S1CpuMode cpu_mode,
                       S1Pattern pattern,
                       size_t tile_bytes,
                       uint32_t qd,
                       uint64_t target_ms,
                       uint64_t min_ops,
                       uint64_t *seq_byte_cursor,
                       uint64_t *lat_scratch,
                       size_t lat_scratch_cap,
                       S1CellResult *out)
{
    memset(out, 0, sizeof(*out));
    out->cpu_mode = cpu_mode;
    out->pattern = pattern;
    out->tile_bytes = tile_bytes;
    out->qd = qd;

    uint32_t simd_threads = 0;
    if (cpu_mode == S1_CPU_SIMD) {
        if (qd < n_cpus) {
            simd_threads = n_cpus - qd;
        } else {
            /* All logical threads have an I/O worker, but I/O workers block in pread();
             * keep 1 AVX2 FMA worker per physical core (n_cpus/2) for sustained contention. */
            simd_threads = (n_cpus >= 2u) ? (n_cpus / 2u) : 1u;
        }
    }
    out->simd_threads = simd_threads;

    uint64_t num_tiles = io_pool->file->size_bytes / (uint64_t)tile_bytes;
    uint64_t start_tile = (*seq_byte_cursor / (uint64_t)tile_bytes) % num_tiles;

    uint64_t flops_start = 0;
    if (simd_threads > 0) {
        s1_simd_pool_begin_window(simd_pool, simd_threads, &flops_start);
    }

    pthread_mutex_lock(&io_pool->mu);
    io_pool->active_qd = qd;
    io_pool->tile_bytes = tile_bytes;
    io_pool->pattern = pattern;
    io_pool->num_tiles = num_tiles;
    io_pool->seq_cursor = start_tile;
    io_pool->total_ops_atomic = 0;
    io_pool->stop_flag = 0;
    io_pool->workers_ready = 0;
    io_pool->workers_done = 0;
    io_pool->min_ops_per_cell = min_ops;
    uint64_t t_start = s1_os_monotonic_ns();
    io_pool->deadline_ns = t_start + target_ms * 1000000ULL;
    io_pool->epoch++;
    pthread_cond_broadcast(&io_pool->cv_start);

    while (io_pool->workers_ready < qd) {
        pthread_cond_wait(&io_pool->cv_done, &io_pool->mu);
    }
    /* Re-anchor deadline right when all QD threads are ready to enter I/O loop */
    t_start = s1_os_monotonic_ns();
    io_pool->deadline_ns = t_start + target_ms * 1000000ULL;
    pthread_cond_broadcast(&io_pool->cv_start);

    while (io_pool->workers_done < qd) {
        pthread_cond_wait(&io_pool->cv_done, &io_pool->mu);
    }
    uint64_t t_end = s1_os_monotonic_ns();
    pthread_mutex_unlock(&io_pool->mu);

    uint64_t flops_done = 0;
    if (simd_threads > 0) {
        flops_done = s1_simd_pool_end_window(simd_pool, flops_start);
    }

    uint64_t total_ops = 0;
    uint64_t total_bytes = 0;
    uint64_t total_lat_ns = 0;
    size_t lat_n = 0;
    int io_err = 0;

    for (uint32_t i = 0; i < qd; i++) {
        S1IoWorker *w = &io_pool->workers[i];
        if (w->io_error) io_err = w->io_error;
        total_ops += w->ops_done;
        total_bytes += w->bytes_done;
        total_lat_ns += w->lat_sum_ns;
        for (uint32_t j = 0; j < w->lat_count && lat_n < lat_scratch_cap; j++) {
            lat_scratch[lat_n++] = w->lat_ns[j];
        }
    }
    if (io_err != 0) {
        fprintf(stderr, "[ERROR] I/O error (%d: %s) at %s %s B=%zu QD=%u\n",
                io_err, strerror(io_err), s1_cpumode_str(cpu_mode),
                s1_pattern_str(pattern), tile_bytes, qd);
        return -1;
    }

    if (pattern == S1_PAT_SEQ) {
        *seq_byte_cursor = (*seq_byte_cursor + total_bytes) % io_pool->file->size_bytes;
    }

    double wall_sec = (double)(t_end - t_start) / 1e9;
    if (wall_sec <= 0.0) wall_sec = 1e-9;

    out->total_ops = total_ops;
    out->total_bytes = total_bytes;
    out->wall_sec = wall_sec;
    out->mb_per_sec = ((double)total_bytes / wall_sec) / 1e6;
    out->mib_per_sec = ((double)total_bytes / wall_sec) / (1024.0 * 1024.0);
    out->gb_per_sec = out->mb_per_sec / 1000.0;
    out->iops = (double)total_ops / wall_sec;
    out->lat_mean_us = total_ops ? ((double)total_lat_ns / (double)total_ops) / 1000.0 : 0.0;
    out->simd_gflops = ((double)flops_done / wall_sec) / 1e9;

    if (lat_n > 0) {
        qsort(lat_scratch, lat_n, sizeof(uint64_t), cmp_u64);
        size_t i50 = (size_t)((double)(lat_n - 1u) * 0.50);
        size_t i95 = (size_t)((double)(lat_n - 1u) * 0.95);
        size_t i99 = (size_t)((double)(lat_n - 1u) * 0.99);
        out->lat_p50_us = (double)lat_scratch[i50] / 1000.0;
        out->lat_p95_us = (double)lat_scratch[i95] / 1000.0;
        out->lat_p99_us = (double)lat_scratch[i99] / 1000.0;
    }

    return 0;
}

/* ============================================================================
 * 4. Main Benchmark Driver & B_opt Analysis
 * ========================================================================== */

static void format_tile_size(size_t bytes, char *out, size_t cap)
{
    if (bytes >= 1024u * 1024u) {
        snprintf(out, cap, "%zu MiB", bytes / (1024u * 1024u));
    } else {
        snprintf(out, cap, "%zu KiB", bytes / 1024u);
    }
}

int main(int argc, char **argv)
{
    const char *backing_path = "/tmp/exp_s1_backing_512m.bin";
    const char *csv_path     = "exp_s1_results.csv";
    uint64_t file_size_bytes = 512ULL * 1024ULL * 1024ULL;
    uint64_t target_ms       = 600ULL;
    uint64_t min_ops         = 128ULL;
    int keep_backing         = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            backing_path = argv[++i];
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--size-mib") == 0 && i + 1 < argc) {
            file_size_bytes = (uint64_t)strtoull(argv[++i], NULL, 10) * 1024ULL * 1024ULL;
        } else if (strcmp(argv[i], "--ms") == 0 && i + 1 < argc) {
            target_ms = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--min-ops") == 0 && i + 1 < argc) {
            min_ops = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--keep-file") == 0) {
            keep_backing = 1;
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--file PATH] [--csv PATH] [--size-mib N] [--ms N] [--min-ops N] [--keep-file]\n", argv[0]);
            return 0;
        }
    }

    uint32_t n_cpus = s1_os_cpu_count();
    printf("===========================================================================\n");
    printf("Exp S1 (Step 0): Universal Storage Tile Profiler (B_opt Benchmark)\n");
    printf("===========================================================================\n");
    printf("Backing file     : %s (%" PRIu64 " MiB)\n", backing_path,
           (uint64_t)(file_size_bytes / (1024ULL * 1024ULL)));
    printf("Logical CPUs     : %u\n", n_cpus);
    printf("SIMD kernel      : %s (q4_repack + FMA)\n",
           S1_HAS_AVX2_FMA ? "AVX2 + FMA" : "Portable Scalar Fallback");
    printf("Cell budget      : >= %" PRIu64 " ms AND >= %" PRIu64 " ops\n", target_ms, min_ops);

    printf("[SETUP] Creating deterministic non-sparse %" PRIu64 " MiB backing file...\n",
           (uint64_t)(file_size_bytes / (1024ULL * 1024ULL)));
    fflush(stdout);
    uint64_t t_create0 = s1_os_monotonic_ns();
    if (s1_os_create_backing_file(backing_path, file_size_bytes) != 0) {
        fprintf(stderr, "Failed to create backing file '%s': %s\n", backing_path, strerror(errno));
        return 1;
    }
    double create_s = (double)(s1_os_monotonic_ns() - t_create0) / 1e9;
    printf("[SETUP] Created + fsync + DONTNEED in %.2f s\n", create_s);

    uint64_t res_before = 0, tot_pages = 0;
    if (s1_os_check_page_cache(backing_path, file_size_bytes, &res_before, &tot_pages) == 0) {
        printf("[CACHE] mincore() before sweep: %" PRIu64 " / %" PRIu64 " pages resident (%.2f%%)\n",
               res_before, tot_pages, tot_pages ? (100.0 * (double)res_before / (double)tot_pages) : 0.0);
    }

    S1OsFile file;
    if (s1_os_open_direct(&file, backing_path, 4096u) != 0) {
        fprintf(stderr, "Failed to open backing file '%s': %s\n", backing_path, strerror(errno));
        return 1;
    }
    printf("[OS]    Cache bypass mode   : %s\n", s1_bypass_mode_str(file.bypass_mode));
    printf("[OS]    O_DIRECT succeeded  : %s\n",
           (file.bypass_mode == S1_BYPASS_O_DIRECT) ? "YES" : "NO (using fallback)");

    S1IoPool io_pool;
    if (s1_io_pool_init(&io_pool, &file) != 0) {
        fprintf(stderr, "Failed to initialize I/O worker pool\n");
        s1_os_close(&file);
        return 1;
    }

    S1SimdPool simd_pool;
    uint32_t max_simd_threads = n_cpus > 0 ? n_cpus : 1u;
    if (s1_simd_pool_init(&simd_pool, max_simd_threads) != 0) {
        fprintf(stderr, "Failed to initialize SIMD load pool\n");
        s1_io_pool_destroy(&io_pool);
        s1_os_close(&file);
        return 1;
    }

    size_t lat_scratch_cap = (size_t)S1_MAX_QD * (size_t)S1_LAT_CAP_PER_WORKER;
    uint64_t *lat_scratch = (uint64_t *)malloc(lat_scratch_cap * sizeof(uint64_t));
    if (!lat_scratch) {
        fprintf(stderr, "Failed to allocate latency scratch buffer\n");
        return 1;
    }

    const size_t tile_sizes[] = {
        4u * 1024u,
        8u * 1024u,
        16u * 1024u,
        32u * 1024u,
        64u * 1024u,
        128u * 1024u,
        256u * 1024u,
        512u * 1024u,
        1024u * 1024u,
        2048u * 1024u
    };
    const uint32_t qds[] = {1u, 2u, 4u, 8u, 16u, 32u};
    const S1Pattern patterns[] = {S1_PAT_SEQ, S1_PAT_RAND};
    const S1CpuMode cpu_modes[] = {S1_CPU_IDLE, S1_CPU_SIMD};

    const size_t n_tiles = sizeof(tile_sizes) / sizeof(tile_sizes[0]);
    const size_t n_qds   = sizeof(qds) / sizeof(qds[0]);
    const size_t n_pats  = sizeof(patterns) / sizeof(patterns[0]);
    const size_t n_modes = sizeof(cpu_modes) / sizeof(cpu_modes[0]);
    const size_t total_cells = n_modes * n_pats * n_tiles * n_qds;

    S1CellResult *results = (S1CellResult *)calloc(total_cells, sizeof(S1CellResult));
    if (!results) {
        fprintf(stderr, "Failed to allocate results array\n");
        return 1;
    }

    /* Warmup: 16 MiB sequential read + 1 SIMD pass so thread stacks/VHDX wake up */
    {
        S1CellResult warm;
        uint64_t cursor = 0;
        s1_run_cell(&io_pool, &simd_pool, n_cpus, S1_CPU_SIMD, S1_PAT_SEQ,
                    256u * 1024u, 4u, 200ULL, 32ULL, &cursor, lat_scratch, lat_scratch_cap, &warm);
        printf("[WARMUP] 256 KiB SEQ QD=4 SIMD warmup: %.1f MB/s (SIMD %.2f GFLOP/s)\n",
               warm.mb_per_sec, warm.simd_gflops);
    }

    uint64_t seq_byte_cursor = 0;
    size_t idx = 0;
    uint64_t sweep_t0 = s1_os_monotonic_ns();

    for (size_t mi = 0; mi < n_modes; mi++) {
        for (size_t pi = 0; pi < n_pats; pi++) {
            for (size_t ti = 0; ti < n_tiles; ti++) {
                for (size_t qi = 0; qi < n_qds; qi++) {
                    S1CellResult *r = &results[idx++];
                    if (s1_run_cell(&io_pool, &simd_pool, n_cpus,
                                    cpu_modes[mi], patterns[pi],
                                    tile_sizes[ti], qds[qi],
                                    target_ms, min_ops,
                                    &seq_byte_cursor,
                                    lat_scratch, lat_scratch_cap, r) != 0) {
                        fprintf(stderr, "Benchmark aborted on I/O error.\n");
                        return 1;
                    }
                    char tstr[32];
                    format_tile_size(r->tile_bytes, tstr, sizeof(tstr));
                    printf("[%3zu/%3zu] %-4s %-4s %-7s QD=%2u (simd=%u): %7.2f MB/s (%5.3f GB/s) | %9.1f IOPS | lat mean/p50/p95/p99 = %7.1f / %7.1f / %7.1f / %7.1f us\n",
                           idx, total_cells,
                           s1_cpumode_str(r->cpu_mode),
                           s1_pattern_str(r->pattern),
                           tstr, r->qd, r->simd_threads,
                           r->mb_per_sec, r->gb_per_sec, r->iops,
                           r->lat_mean_us, r->lat_p50_us, r->lat_p95_us, r->lat_p99_us);
                    fflush(stdout);
                }
            }
        }
    }
    double sweep_sec = (double)(s1_os_monotonic_ns() - sweep_t0) / 1e9;

    uint64_t res_after = 0;
    if (s1_os_check_page_cache(backing_path, file_size_bytes, &res_after, &tot_pages) == 0) {
        printf("\n[CACHE] mincore() after sweep : %" PRIu64 " / %" PRIu64 " pages resident (%.2f%%) -> %s\n",
               res_after, tot_pages,
               tot_pages ? (100.0 * (double)res_after / (double)tot_pages) : 0.0,
               (res_after == 0) ? "VERIFIED 0 PAGE-CACHE CHEATING" : "WARNING: RESIDENCY > 0");
    }

    /* Compute peak sequential O_DIRECT bandwidth per mode and overall (IDLE) */
    double peak_seq_by_mode[2] = {0.0, 0.0};
    size_t peak_seq_idx[2] = {0, 0};
    for (size_t i = 0; i < total_cells; i++) {
        if (results[i].pattern == S1_PAT_SEQ) {
            int m = (int)results[i].cpu_mode;
            if (results[i].mb_per_sec > peak_seq_by_mode[m]) {
                peak_seq_by_mode[m] = results[i].mb_per_sec;
                peak_seq_idx[m] = i;
            }
        }
    }
    double peak_seq_idle = peak_seq_by_mode[S1_CPU_IDLE] > 0.0 ? peak_seq_by_mode[S1_CPU_IDLE] : 1.0;

    for (size_t i = 0; i < total_cells; i++) {
        int m = (int)results[i].cpu_mode;
        double denom_mode = peak_seq_by_mode[m] > 0.0 ? peak_seq_by_mode[m] : 1.0;
        results[i].pct_peak_seq_mode = 100.0 * results[i].mb_per_sec / denom_mode;
        results[i].pct_peak_seq_idle = 100.0 * results[i].mb_per_sec / peak_seq_idle;
    }

    /* Write CSV */
    FILE *fcsv = fopen(csv_path, "w");
    if (fcsv) {
        fprintf(fcsv, "cpu_mode,simd_threads,pattern,tile_bytes,tile_label,qd,ops,bytes,wall_sec,"
                      "mb_per_sec,mib_per_sec,gb_per_sec,iops,lat_mean_us,lat_p50_us,lat_p95_us,lat_p99_us,"
                      "pct_peak_seq_mode,pct_peak_seq_idle,simd_gflops\n");
        for (size_t i = 0; i < total_cells; i++) {
            const S1CellResult *r = &results[i];
            char tstr[32];
            format_tile_size(r->tile_bytes, tstr, sizeof(tstr));
            fprintf(fcsv, "%s,%u,%s,%zu,%s,%u,%" PRIu64 ",%" PRIu64 ",%.6f,"
                          "%.4f,%.4f,%.6f,%.2f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.4f\n",
                    s1_cpumode_str(r->cpu_mode), r->simd_threads,
                    s1_pattern_str(r->pattern), r->tile_bytes, tstr, r->qd,
                    r->total_ops, r->total_bytes, r->wall_sec,
                    r->mb_per_sec, r->mib_per_sec, r->gb_per_sec, r->iops,
                    r->lat_mean_us, r->lat_p50_us, r->lat_p95_us, r->lat_p99_us,
                    r->pct_peak_seq_mode, r->pct_peak_seq_idle, r->simd_gflops);
        }
        fclose(fcsv);
        printf("[CSV]   Wrote %zu rows to %s\n", total_cells, csv_path);
    }

    /* Print B_opt Summary */
    printf("\n===========================================================================\n");
    printf("B_OPT ANALYSIS SUMMARY (Sweep wall time: %.2f s)\n", sweep_sec);
    printf("===========================================================================\n");
    for (int m = 0; m < 2; m++) {
        const S1CellResult *pk = &results[peak_seq_idx[m]];
        char tstr[32];
        format_tile_size(pk->tile_bytes, tstr, sizeof(tstr));
        printf("Peak Sequential O_DIRECT (%-4s): %.2f MB/s (%.3f GB/s) at B_tile=%s, QD=%u\n",
               s1_cpumode_str((S1CpuMode)m), pk->mb_per_sec, pk->gb_per_sec, tstr, pk->qd);
    }

    for (int m = 0; m < 2; m++) {
        printf("\n--- Random-Read Scaling vs Peak Sequential (%s) ---\n", s1_cpumode_str((S1CpuMode)m));
        int found_bopt = 0;
        size_t bopt_bytes = 0;
        uint32_t bopt_cross_qd = 0;
        uint32_t bopt_sat_qd = 0;
        double bopt_peak_mb = 0.0;

        for (size_t ti = 0; ti < n_tiles; ti++) {
            size_t tb = tile_sizes[ti];
            double best_mb = 0.0;
            uint32_t best_qd = 0;
            double best_pct_idle = 0.0;
            double best_pct_mode = 0.0;
            uint32_t first_80_qd = 0;
            uint32_t sat_95_qd = 0;

            for (size_t qi = 0; qi < n_qds; qi++) {
                uint32_t qd = qds[qi];
                for (size_t i = 0; i < total_cells; i++) {
                    const S1CellResult *r = &results[i];
                    if ((int)r->cpu_mode == m && r->pattern == S1_PAT_RAND &&
                        r->tile_bytes == tb && r->qd == qd) {
                        if (r->mb_per_sec > best_mb) {
                            best_mb = r->mb_per_sec;
                            best_qd = qd;
                            best_pct_idle = r->pct_peak_seq_idle;
                            best_pct_mode = r->pct_peak_seq_mode;
                        }
                        if (first_80_qd == 0 && r->pct_peak_seq_mode >= 80.0) {
                            first_80_qd = qd;
                        }
                    }
                }
            }
            for (size_t qi = 0; qi < n_qds; qi++) {
                uint32_t qd = qds[qi];
                for (size_t i = 0; i < total_cells; i++) {
                    const S1CellResult *r = &results[i];
                    if ((int)r->cpu_mode == m && r->pattern == S1_PAT_RAND &&
                        r->tile_bytes == tb && r->qd == qd) {
                        if (sat_95_qd == 0 && r->mb_per_sec >= 0.95 * best_mb) {
                            sat_95_qd = qd;
                        }
                    }
                }
            }

            char tstr[32];
            format_tile_size(tb, tstr, sizeof(tstr));
            printf("  B_tile=%-7s : peak_rand=%7.2f MB/s at QD=%2u (sat>=95%% at QD=%2u) | %5.1f%% mode-seq (%5.1f%% idle-seq)\n",
                   tstr, best_mb, best_qd, sat_95_qd, best_pct_mode, best_pct_idle);

            if (!found_bopt && best_pct_mode >= 80.0) {
                found_bopt = 1;
                bopt_bytes = tb;
                bopt_cross_qd = first_80_qd;
                bopt_sat_qd = sat_95_qd;
                bopt_peak_mb = best_mb;
            }
        }
        if (found_bopt) {
            char tstr[32];
            format_tile_size(bopt_bytes, tstr, sizeof(tstr));
            printf("  => B_opt (%s): %s (crosses >=80%% at QD=%u, saturates >=95%% at QD=%u, peak %.2f MB/s)\n",
                   s1_cpumode_str((S1CpuMode)m), tstr, bopt_cross_qd, bopt_sat_qd, bopt_peak_mb);
        } else {
            printf("  => B_opt (%s): NOT REACHED (>=80%% threshold not met up to 2 MiB)\n",
                   s1_cpumode_str((S1CpuMode)m));
        }
    }

    free(results);
    free(lat_scratch);
    s1_simd_pool_destroy(&simd_pool);
    s1_io_pool_destroy(&io_pool);
    s1_os_close(&file);

    if (!keep_backing) {
        if (unlink(backing_path) == 0) {
            printf("\n[CLEANUP] Removed temporary backing file %s\n", backing_path);
        } else {
            fprintf(stderr, "\n[WARN] Could not remove %s: %s\n", backing_path, strerror(errno));
        }
    }
    return 0;
}
