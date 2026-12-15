#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const uint8_t *buf;
    size_t start;
    size_t end;
    int iters;
    double sink;
} ReadTask;

static void *read_worker(void *arg) {
    ReadTask *t = (ReadTask *)arg;
    const uint8_t *p0 = t->buf + t->start;
    size_t len = t->end - t->start;
    size_t n256 = len / 256;

    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();

    for (int it = 0; it < t->iters; ++it) {
        const __m256i *p = (const __m256i *)p0;
        for (size_t i = 0; i < n256; ++i) {
            __m256i v0 = _mm256_load_si256(p + 0);
            __m256i v1 = _mm256_load_si256(p + 1);
            __m256i v2 = _mm256_load_si256(p + 2);
            __m256i v3 = _mm256_load_si256(p + 3);
            __m256i v4 = _mm256_load_si256(p + 4);
            __m256i v5 = _mm256_load_si256(p + 5);
            __m256i v6 = _mm256_load_si256(p + 6);
            __m256i v7 = _mm256_load_si256(p + 7);
            acc0 = _mm256_xor_si256(acc0, _mm256_xor_si256(v0, v4));
            acc1 = _mm256_xor_si256(acc1, _mm256_xor_si256(v1, v5));
            acc2 = _mm256_xor_si256(acc2, _mm256_xor_si256(v2, v6));
            acc3 = _mm256_xor_si256(acc3, _mm256_xor_si256(v3, v7));
            p += 8;
        }
    }
    __m256i comb = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, comb);
    t->sink = (double)(tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3]);
    return NULL;
}

static double bench_read_bw(const char *label, size_t bytes, int n_threads, int iters, int use_thp) {
    size_t aligned = (bytes + 2097151u) & ~2097151u;
    void *mem = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { perror("mmap"); exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(mem, aligned, use_thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
    memset(mem, 0x5A, aligned);

    // Warmup
    ReadTask tasks[8];
    pthread_t th[8];
    size_t chunk = (bytes / (size_t)n_threads) & ~255u;
    for (int t = 0; t < n_threads; ++t) {
        tasks[t].buf = (const uint8_t *)mem;
        tasks[t].start = (size_t)t * chunk;
        tasks[t].end = (t == n_threads - 1) ? (bytes & ~255u) : (size_t)(t + 1) * chunk;
        tasks[t].iters = 1;
        tasks[t].sink = 0.0;
    }
    for (int t = 0; t < n_threads; ++t) pthread_create(&th[t], NULL, read_worker, &tasks[t]);
    for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);

    double best_gbps = 0.0;
    volatile double sink = 0.0;
    for (int r = 0; r < 5; ++r) {
        for (int t = 0; t < n_threads; ++t) tasks[t].iters = iters;
        double t0 = now_sec();
        for (int t = 0; t < n_threads; ++t) pthread_create(&th[t], NULL, read_worker, &tasks[t]);
        for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
        double dt = now_sec() - t0;
        for (int t = 0; t < n_threads; ++t) sink += tasks[t].sink;
        double gbps = ((double)(bytes & ~255u) * (double)iters) / dt / 1e9;
        if (gbps > best_gbps) best_gbps = gbps;
    }
    munmap(mem, aligned);
    (void)sink;
    printf("  %-34s | %2dT | %7.2f GB/s\n", label, n_threads, best_gbps);
    return best_gbps;
}

typedef struct {
    int64_t iters;
    double sink;
} FmaTask;

static void *fma_worker(void *arg) {
    FmaTask *t = (FmaTask *)arg;
    __m256 a0 = _mm256_set1_ps(1.0001f), a1 = _mm256_set1_ps(1.0002f);
    __m256 a2 = _mm256_set1_ps(1.0003f), a3 = _mm256_set1_ps(1.0004f);
    __m256 a4 = _mm256_set1_ps(1.0005f), a5 = _mm256_set1_ps(1.0006f);
    __m256 a6 = _mm256_set1_ps(1.0007f), a7 = _mm256_set1_ps(1.0008f);
    __m256 a8 = _mm256_set1_ps(1.0009f), a9 = _mm256_set1_ps(1.0010f);
    __m256 m  = _mm256_set1_ps(0.999999f);
    __m256 b  = _mm256_set1_ps(0.000001f);

    for (int64_t i = 0; i < t->iters; ++i) {
        a0 = _mm256_fmadd_ps(a0, m, b);
        a1 = _mm256_fmadd_ps(a1, m, b);
        a2 = _mm256_fmadd_ps(a2, m, b);
        a3 = _mm256_fmadd_ps(a3, m, b);
        a4 = _mm256_fmadd_ps(a4, m, b);
        a5 = _mm256_fmadd_ps(a5, m, b);
        a6 = _mm256_fmadd_ps(a6, m, b);
        a7 = _mm256_fmadd_ps(a7, m, b);
        a8 = _mm256_fmadd_ps(a8, m, b);
        a9 = _mm256_fmadd_ps(a9, m, b);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                             _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(_mm256_add_ps(a6, a7), _mm256_add_ps(a8, a9))));
    float out[8];
    _mm256_storeu_ps(out, s);
    t->sink = out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7];
    return NULL;
}

static double bench_fma_peak(int n_threads) {
    int64_t iters = 40000000LL; // 40M * 10 FMAs * 16 FLOPs = 6.4 GFLOP per thread
    FmaTask tasks[8];
    pthread_t th[8];
    double best = 0.0;
    volatile double sink = 0.0;
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < n_threads; ++t) { tasks[t].iters = iters; tasks[t].sink = 0.0; }
        double t0 = now_sec();
        for (int t = 0; t < n_threads; ++t) pthread_create(&th[t], NULL, fma_worker, &tasks[t]);
        for (int t = 0; t < n_threads; ++t) pthread_join(th[t], NULL);
        double dt = now_sec() - t0;
        for (int t = 0; t < n_threads; ++t) sink += tasks[t].sink;
        double gflops = ((double)n_threads * (double)iters * 10.0 * 16.0) / dt / 1e9;
        if (gflops > best) best = gflops;
    }
    (void)sink;
    printf("  AVX2 FP32 FMA Peak                 | %2dT | %7.2f GFLOP/s\n", n_threads, best);
    return best;
}

int main(void) {
    printf("=== Broadwell i5-5300U Hardware Physics Roofline Probe ===\n\n");
    printf("[1] Memory Hierarchy STREAM Read Bandwidth (AVX2 256-bit unrolled)\n");
    bench_read_bw("L1d (16 KiB/thr)",    16 * 1024,          1, 400000, 0);
    bench_read_bw("L1d (32 KiB total)",  32 * 1024,          2, 400000, 0);
    bench_read_bw("L2  (128 KiB/thr)",   128 * 1024,         1,  60000, 0);
    bench_read_bw("L2  (256 KiB total)", 256 * 1024,         2,  60000, 0);
    bench_read_bw("L3  (1.5 MiB total)", 1536 * 1024,        2,   6000, 0);
    bench_read_bw("L3  (1.5 MiB total)", 1536 * 1024,        4,   6000, 0);

    double bw_ddr_1t_4k  = bench_read_bw("DDR3 (128 MiB, 4K pages)",    128 * 1024 * 1024, 1, 8, 0);
    double bw_ddr_2t_4k  = bench_read_bw("DDR3 (128 MiB, 4K pages)",    128 * 1024 * 1024, 2, 8, 0);
    double bw_ddr_4t_4k  = bench_read_bw("DDR3 (128 MiB, 4K pages)",    128 * 1024 * 1024, 4, 8, 0);
    double bw_ddr_2t_thp = bench_read_bw("DDR3 (128 MiB, MADV_HUGEPAGE)", 128 * 1024 * 1024, 2, 8, 1);
    double bw_ddr_4t_thp = bench_read_bw("DDR3 (128 MiB, MADV_HUGEPAGE)", 128 * 1024 * 1024, 4, 8, 1);

    printf("\n[2] AVX2+FMA FP32 Peak Compute\n");
    double fma_1t = bench_fma_peak(1);
    double fma_2t = bench_fma_peak(2);
    double fma_4t = bench_fma_peak(4);

    double bw_peak = bw_ddr_2t_thp;
    if (bw_ddr_4t_thp > bw_peak) bw_peak = bw_ddr_4t_thp;
    if (bw_ddr_2t_4k > bw_peak) bw_peak = bw_ddr_2t_4k;
    if (bw_ddr_4t_4k > bw_peak) bw_peak = bw_ddr_4t_4k;

    double ridge_2t = fma_2t / bw_peak;
    printf("\n[3] Roofline Summary & Theoretical Decode Ceilings (Peak DDR3 = %.2f GB/s)\n", bw_peak);
    printf("  1T DDR3 = %.2f GB/s | 2T DDR3 = %.2f GB/s (THP: %.2f) | 4T DDR3 = %.2f GB/s (THP: %.2f)\n",
           bw_ddr_1t_4k, bw_ddr_2t_4k, bw_ddr_2t_thp, bw_ddr_4t_4k, bw_ddr_4t_thp);
    printf("  Compute Peak: 1T = %.1f GFLOP/s | 2T = %.1f GFLOP/s | 4T = %.1f GFLOP/s\n",
           fma_1t, fma_2t, fma_4t);
    printf("  Ridge Point (FP32 FMA / DDR3): %.2f FLOP/Byte\n\n", ridge_2t);

    struct { const char *name; double mib; } ws[] = {
        {"llm.asm Q8_0 full (614 MiB/tok)",                     614.0},
        {"Qwen3.5-0.8B Q4_K/Q6_K exact (598 MiB file, ~511 MiB active)", 511.0},
        {"Qwen3.5-0.8B Q4_K/Q6_K + Sieve 1b (body+31MiB sketch)", 335.0},
        {"Qwen3.5-0.8B Q4_K body (270 MiB) + Sieve 1b (31 MiB)", 301.0},
        {"Qwen3.5-0.8B Q4_K + 50% FFN-down skip + Sieve (250 MiB)", 250.0},
        {"Qwen3.5-0.8B 3-bit body (200 MiB) + Sieve (31 MiB)",   231.0},
        {"Qwen3.5-0.8B 2-bit body (135 MiB) + Sieve (31 MiB)",   166.0},
        {"Speculative 3-tok/pass on Q4_K+Sieve (~112 MiB/tok)",  112.0},
    };
    printf("  %-58s | %8s | %12s\n", "Working Set Read Per Decoded Token", "MiB/tok", "Ceiling tok/s");
    printf("  -----------------------------------------------------------+----------+-------------\n");
    for (size_t i = 0; i < sizeof(ws)/sizeof(ws[0]); ++i) {
        double bytes_tok = ws[i].mib * 1048576.0;
        double ceil_tps = (bw_peak * 1e9) / bytes_tok;
        printf("  %-58s | %8.1f | %10.2f\n", ws[i].name, ws[i].mib, ceil_tps);
    }
    return 0;
}
