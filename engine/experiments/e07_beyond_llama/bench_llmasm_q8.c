#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/*
 * llm.asm-style AVX2 Q8_0 GEMV micro-benchmark on Broadwell i5-5300U.
 *
 * Q8_0 block (34 bytes per 32 weights, or 36 bytes padded / split scale+quants like llm.asm):
 *   llm.asm stores weights in contiguous Q8_0 blocks (32 int8 weights + 1 fp32/fp16 scale,
 *   often split into aligned int8 payload + separate fp32 scales for 32-byte aligned vmovdqa)
 *   and computes dot products using sign-trick AVX2:
 *     ax = vabsb(w)  (or vpabsb + vpsignb on x)
 *     prod16 = vpmaddubsw(abs_w, sign_x)
 *     prod32 = vpmaddwd(prod16, ones16)
 *     sum_f32 += cvtepi32_ps(prod32) * (scale_w * scale_x)
 *   Uses MADV_HUGEPAGE on mmap'd/anonymous weights and persistent worker threads.
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const int8_t *w_q;      // [M, K] contiguous 32-byte aligned
    const float  *w_s;      // [M, K/32] per-block scale (split layout like llm.asm for peak AVX2 alignment)
    const int8_t *x_q;      // [K]
    const float  *x_s;      // [K/32]
    float        *y;        // [M]
    int M, K;
    int r0, r1;
    int iters;
} Q8Task;

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// 2-row unrolled llm.asm-style Q8_0 vpmaddubsw GEMV kernel
static void q8_gemv_range(const Q8Task *t) {
    const int K = t->K;
    const int nb = K / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int it = 0; it < t->iters; ++it) {
        int r = t->r0;
        for (; r + 1 < t->r1; r += 2) {
            const int8_t *w0 = t->w_q + (size_t)r * K;
            const int8_t *w1 = w0 + K;
            const float *s0 = t->w_s + (size_t)r * nb;
            const float *s1 = s0 + nb;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();

            for (int b = 0; b < nb; ++b) {
                __m256i xv = _mm256_load_si256((const __m256i *)(t->x_q + b * 32));
                __m256i wv0 = _mm256_load_si256((const __m256i *)(w0 + b * 32));
                __m256i wv1 = _mm256_load_si256((const __m256i *)(w1 + b * 32));

                // Unsigned-signed trick: |w| * sign(x, w)
                __m256i aw0 = _mm256_abs_epi8(wv0);
                __m256i sx0 = _mm256_sign_epi8(xv, wv0);
                __m256i p0  = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, sx0), ones16);

                __m256i aw1 = _mm256_abs_epi8(wv1);
                __m256i sx1 = _mm256_sign_epi8(xv, wv1);
                __m256i p1  = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, sx1), ones16);

                float xs = t->x_s[b];
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0[b] * xs), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1[b] * xs), acc1);
            }
            t->y[r]     = hsum256_ps(acc0);
            t->y[r + 1] = hsum256_ps(acc1);
        }
        for (; r < t->r1; ++r) {
            const int8_t *w0 = t->w_q + (size_t)r * K;
            const float *s0 = t->w_s + (size_t)r * nb;
            __m256 acc0 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                __m256i xv = _mm256_load_si256((const __m256i *)(t->x_q + b * 32));
                __m256i wv0 = _mm256_load_si256((const __m256i *)(w0 + b * 32));
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv0), _mm256_sign_epi8(xv, wv0)), ones16);
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0[b] * t->x_s[b]), acc0);
            }
            t->y[r] = hsum256_ps(acc0);
        }
    }
}

static void *q8_worker(void *arg) {
    q8_gemv_range((const Q8Task *)arg);
    return NULL;
}

static double bench_q8(const char *label, int M, int K, int n_threads, int iters, int use_thp) {
    int nb = K / 32;
    size_t wq_bytes = (size_t)M * (size_t)K;
    size_t ws_bytes = (size_t)M * (size_t)nb * sizeof(float);
    size_t tot_alloc = ((wq_bytes + ws_bytes + 2097151u) & ~2097151u);

    uint8_t *mem = (uint8_t *)mmap(NULL, tot_alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { perror("mmap"); exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(mem, tot_alloc, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
    int8_t *w_q = (int8_t *)mem;
    float  *w_s = (float *)(mem + ((wq_bytes + 63u) & ~63u));
    int8_t *x_q = (int8_t *)aligned_alloc(64, (size_t)K);
    float  *x_s = (float *)aligned_alloc(64, (size_t)nb * sizeof(float));
    float  *y   = (float *)aligned_alloc(64, (size_t)M * sizeof(float));

    for (size_t i = 0; i < wq_bytes; ++i) w_q[i] = (int8_t)((i * 7 + 3) % 127 - 63);
    for (size_t i = 0; i < (size_t)M * nb; ++i) w_s[i] = 0.01f;
    for (int i = 0; i < K; ++i) x_q[i] = (int8_t)((i * 5 + 1) % 127 - 63);
    for (int i = 0; i < nb; ++i) x_s[i] = 0.02f;

    Q8Task tasks[8];
    pthread_t th[8];
    int chunk = (M / n_threads) & ~1;
    for (int t = 0; t < n_threads; ++t) {
        tasks[t] = (Q8Task){w_q, w_s, x_q, x_s, y, M, K, t * chunk, (t == n_threads - 1) ? M : (t + 1) * chunk, 1};
    }
    // Warmup
    for (int t = 0; t < n_threads; ++t) pthread_create(&th[t], NULL, q8_worker, &tasks[t]);
    for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);

    double best_gbps = 0.0;
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < n_threads; ++t) tasks[t].iters = iters;
        double t0 = now_sec();
        for (int t = 0; t < n_threads; ++t) pthread_create(&th[t], NULL, q8_worker, &tasks[t]);
        for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
        double dt = now_sec() - t0;
        double gbps = ((double)(wq_bytes + ws_bytes) * (double)iters) / dt / 1e9;
        if (gbps > best_gbps) best_gbps = gbps;
    }

    // Implied Q8_0 model tok/s for 614 MiB (0.6B Q8_0 like llm.asm) and 754M*1.0625B = 764 MiB (Qwen3.5-0.8B Q8_0)
    double tps_614 = (best_gbps * 1e9) / (614.0 * 1048576.0);
    double tps_764 = (best_gbps * 1e9) / (764.0 * 1048576.0);
    printf("  %-30s | %2dT | %s | %6.2f GB/s | 614MiB->%5.2f tok/s | 764MiB(Qwen3.5-0.8B Q8)->%5.2f tok/s\n",
           label, n_threads, use_thp ? "THP" : " 4K", best_gbps, tps_614, tps_764);

    munmap(mem, tot_alloc);
    free(x_q); free(x_s); free(y);
    return best_gbps;
}

int main(void) {
    printf("=== llm.asm-style AVX2 Q8_0 (vpmaddubsw) GEMV Benchmark on Broadwell i5-5300U ===\n");
    // Matrix size ~ 64 MiB (exceeds 3 MiB L3 by >20x, forces DDR3 streaming)
    // M = 65536, K = 1024 -> 64 MiB int8 + 8 MiB fp32 scales = 72 MiB
    bench_q8("Q8_0 65536x1024 (72 MiB)", 65536, 1024, 1, 8, 0);
    bench_q8("Q8_0 65536x1024 (72 MiB)", 65536, 1024, 2, 8, 0);
    bench_q8("Q8_0 65536x1024 (72 MiB)", 65536, 1024, 2, 8, 1);
    bench_q8("Q8_0 65536x1024 (72 MiB)", 65536, 1024, 4, 8, 0);
    bench_q8("Q8_0 65536x1024 (72 MiB)", 65536, 1024, 4, 8, 1);
    // FFN-like shape: 16384x3584 (~64 MiB)
    bench_q8("Q8_0 16384x3584 (63 MiB)", 16384, 3584, 2, 8, 1);
    bench_q8("Q8_0 16384x3584 (63 MiB)", 16384, 3584, 4, 8, 1);
    return 0;
}
