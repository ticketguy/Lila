#ifndef E08_COMMON_H
#define E08_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define E08_HAS_AVX2 1
#else
#define E08_HAS_AVX2 0
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#define E08_HAS_NEON 1
#else
#define E08_HAS_NEON 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define E08_PREFETCH(p) __builtin_prefetch((p), 0, 1)
#else
#define E08_PREFETCH(p) ((void)(p))
#endif

/* ─────────────────────────── Timing & Memory Helpers ─────────────────────────── */

static inline uint64_t e08_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double e08_now_ms(void) {
    return (double)e08_now_ns() * 1e-6;
}

static inline double e08_now_sec(void) {
    return (double)e08_now_ns() * 1e-9;
}

static inline void *e08_aligned_alloc(size_t align, size_t size) {
    if (align < sizeof(void *)) align = sizeof(void *);
    if (size == 0u) size = align;
    size_t padded = (size + align - 1u) & ~(align - 1u);
    return aligned_alloc(align, padded);
}

static inline void e08_aligned_free(void *ptr) {
    free(ptr);
}

static inline void e08_madvise_hugepage(void *ptr, size_t size) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && size >= (2u << 20)) {
        (void)madvise(ptr, size, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)size;
#endif
}

static inline void e08_madvise_mode(void *ptr, size_t size, int advice) {
#if defined(__linux__)
    if (ptr && size > 0u) {
        (void)madvise(ptr, size, advice);
    }
#else
    (void)ptr;
    (void)size;
    (void)advice;
#endif
}

static inline size_t e08_rss_bytes(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return 0u;
    char line[256];
    size_t kb = 0u;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            kb = (size_t)strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return kb * 1024u;
#else
    return 0u;
#endif
}

static inline void e08_page_faults(uint64_t *out_minflt, uint64_t *out_majflt) {
#if defined(__linux__)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        if (out_minflt) *out_minflt = (uint64_t)ru.ru_minflt;
        if (out_majflt) *out_majflt = (uint64_t)ru.ru_majflt;
        return;
    }
#endif
    if (out_minflt) *out_minflt = 0u;
    if (out_majflt) *out_majflt = 0u;
}

static inline uint32_t e08_online_cpus(void) {
#if defined(__linux__)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return (uint32_t)n;
#endif
    return 1u;
}

static inline int e08_host_has_avx2_fma_f16c(void) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0u, NULL) < 7u) return 0;
    __cpuid_count(1u, 0u, eax, ebx, ecx, edx);
    uint32_t need = (1u << 12) | (1u << 27) | (1u << 29); /* FMA | OSXSAVE | F16C */
    if ((ecx & need) != need) return 0;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6u) != 0x6u) return 0;
    __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) ? 1 : 0;
#else
    return 0;
#endif
}

static inline const char *e08_build_isa_name(void) {
#if E08_HAS_AVX2
    return "AVX2+FMA+F16C";
#elif E08_HAS_NEON
    return "ARM_NEON";
#else
    return "Portable_Scalar_C11";
#endif
}

/* ─────────────────────────── Portable FP16 <-> FP32 ─────────────────────────── */

static inline float e08_f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t e08_f32_to_f16_scalar(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            half_mant++;
        }
        return (uint16_t)(sign | half_mant);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t half_mant = mant >> 13;
    if (round_bit && (sticky != 0u || (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_mant);
}

static inline float e08_f16_to_f32(uint16_t h) {
#if E08_HAS_AVX2
    return _cvtsh_ss(h);
#else
    return e08_f16_to_f32_scalar(h);
#endif
}

static inline uint16_t e08_f32_to_f16(float f) {
#if E08_HAS_AVX2
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    return e08_f32_to_f16_scalar(f);
#endif
}

/* ─────────────────────────── PRNG & Error Metrics ─────────────────────────── */

static inline uint64_t e08_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline float e08_rand_u01(uint64_t *state) {
    uint64_t r = e08_splitmix64(state);
    return (float)((r >> 40) * (1.0 / 16777216.0));
}

static inline float e08_rand_normal(uint64_t *state) {
    /* Central-limit sum of 6 uniforms -> zero mean, unit variance */
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        s += e08_rand_u01(state) - 0.5f;
    }
    return s * 1.41421356f;
}

static inline double e08_cosine_sim(const float *a, const float *b, size_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double da = (double)a[i];
        double db = (double)b[i];
        ab += da * db;
        aa += da * da;
        bb += db * db;
    }
    double denom = sqrt(aa) * sqrt(bb);
    return (denom > 0.0) ? (ab / denom) : 1.0;
}

static inline double e08_rel_l2(const float *ref, const float *est, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)ref[i] - (double)est[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    if (den <= 1e-30) return sqrt(num);
    return sqrt(num / den);
}

#if E08_HAS_AVX2
static inline float e08_hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

/* ─────────────────────────── Lightweight Pthread Pool ─────────────────────────── */

typedef void (*E08TaskFn)(int tid, int n_threads, void *ctx);

typedef struct {
    uint32_t n_threads;
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    E08TaskFn fn;
    void *ctx;
    uint64_t epoch;
    uint32_t active_workers;
    int shutdown;
} E08Pool;

typedef struct {
    E08Pool *pool;
    int tid;
} E08WorkerArg;

static inline void *e08_worker_main(void *varg) {
    E08WorkerArg *warg = (E08WorkerArg *)varg;
    E08Pool *p = warg->pool;
    int tid = warg->tid;
    free(warg);

    uint64_t my_epoch = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->epoch == my_epoch) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_epoch = p->epoch;
        E08TaskFn fn = p->fn;
        void *ctx = p->ctx;
        int nt = (int)p->n_threads;
        pthread_mutex_unlock(&p->mu);

        if (fn) fn(tid, nt, ctx);

        pthread_mutex_lock(&p->mu);
        p->active_workers--;
        if (p->active_workers == 0u) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static inline int e08_pool_init(E08Pool *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads == 0u) n_threads = 1u;
    p->n_threads = n_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    if (n_threads > 1u) {
        p->threads = (pthread_t *)calloc(n_threads - 1u, sizeof(pthread_t));
        if (!p->threads) return -1;
        for (uint32_t t = 1u; t < n_threads; ++t) {
            E08WorkerArg *wa = (E08WorkerArg *)malloc(sizeof(E08WorkerArg));
            if (!wa) return -1;
            wa->pool = p;
            wa->tid = (int)t;
            if (pthread_create(&p->threads[t - 1u], NULL, e08_worker_main, wa) != 0) {
                free(wa);
                return -1;
            }
        }
    }
    return 0;
}

static inline void e08_pool_run(E08Pool *p, E08TaskFn fn, void *ctx) {
    if (!p || !fn) return;
    if (p->n_threads <= 1u) {
        fn(0, 1, ctx);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->active_workers = p->n_threads - 1u;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    fn(0, (int)p->n_threads, ctx);

    pthread_mutex_lock(&p->mu);
    while (p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static inline void e08_pool_destroy(E08Pool *p) {
    if (!p) return;
    if (p->n_threads > 1u && p->threads) {
        pthread_mutex_lock(&p->mu);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t t = 1u; t < p->n_threads; ++t) {
            pthread_join(p->threads[t - 1u], NULL);
        }
        free(p->threads);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
}

#endif /* E08_COMMON_H */
