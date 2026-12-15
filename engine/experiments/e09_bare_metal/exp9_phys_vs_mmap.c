/*
 * exp9_phys_vs_mmap.c — Physical Static Arena vs. Linux mmap + MADV_HUGEPAGE Benchmark
 *
 * Measures on Broadwell x86-64:
 *   1. Pre-faulted contiguous physical-style static arena (MAP_POPULATE + mlock, 4 KiB-aligned)
 *      vs. cold file-backed mmap vs. warm anonymous mmap + MADV_HUGEPAGE.
 *   2. RDTSC p50 / p95 / p99 latency jitter in cycles and nanoseconds.
 *   3. Exact Anchor state snapshot/restore cost in a flat physical arena (zero malloc).
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../../asi/asi_mcu.h"

#define BENCH_IN_DIM    1024u
#define BENCH_HID_DIM   1024u
#define BENCH_OUT_DIM   64u
#define BENCH_ITERS     200u
#define ANCHOR_BYTES    (64u * 1024u)
#define ANCHOR_ITERS    1000u

static inline uint64_t rdtsc_start(void)
{
    uint32_t lo, hi;
    __asm__ volatile ("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t rdtsc_end(void)
{
    uint32_t lo, hi;
    __asm__ volatile ("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) :: "rcx", "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double calibrate_tsc_ghz(void)
{
    uint64_t ns0 = monotonic_ns();
    uint64_t c0 = rdtsc_start();
    struct timespec req = {0, 20000000L}; /* 20 ms */
    nanosleep(&req, NULL);
    uint64_t c1 = rdtsc_end();
    uint64_t ns1 = monotonic_ns();
    double dt_ns = (double)(ns1 - ns0);
    if (dt_ns <= 0.0) return 2.3;
    return (double)(c1 - c0) / dt_ns;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void print_percentiles(const char *label, uint64_t *samples, size_t n, double tsc_ghz)
{
    qsort(samples, n, sizeof(uint64_t), cmp_u64);
    uint64_t p50 = samples[(n * 50u) / 100u];
    uint64_t p95 = samples[(n * 95u) / 100u];
    uint64_t p99 = samples[(n * 99u) / 100u];
    printf("%-34s | p50=%9llu cyc (%7.1f ns) | p95=%9llu cyc (%7.1f ns) | p99=%9llu cyc (%7.1f ns)\n",
           label,
           (unsigned long long)p50, (double)p50 / tsc_ghz,
           (unsigned long long)p95, (double)p95 / tsc_ghz,
           (unsigned long long)p99, (double)p99 / tsc_ghz);
}

static void wr_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_u64(uint8_t *p, uint64_t v)
{
    wr_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    wr_u32(p + 4, (uint32_t)(v >> 32));
}

static void wr_f32(uint8_t *p, float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    wr_u32(p, u);
}

static size_t build_bench_cartridge(uint8_t **out_buf)
{
    /* 2-layer MLP: 1024 -> 1024 -> 64 F32 (~4.25 MiB) */
    size_t sz_fc0_w = (size_t)BENCH_HID_DIM * BENCH_IN_DIM * 4u;
    size_t sz_fc0_b = (size_t)BENCH_HID_DIM * 4u;
    size_t sz_fc1_w = (size_t)BENCH_OUT_DIM * BENCH_HID_DIM * 4u;
    size_t sz_fc1_b = (size_t)BENCH_OUT_DIM * 4u;

    size_t w_hdr = 16u + 4u * 80u;
    size_t w_sec_sz = w_hdr + sz_fc0_w + sz_fc0_b + sz_fc1_w + sz_fc1_b;
    size_t sec_off = 4096u; /* 4 KiB-aligned weights section */
    size_t total_sz = (sec_off + w_sec_sz + 4095u) & ~(size_t)4095u;

    uint8_t *buf = (uint8_t *)aligned_alloc(4096u, total_sz);
    if (!buf) return 0u;
    memset(buf, 0, total_sz);

    /* File Header (64B) */
    wr_u32(buf + 0, ASI_MCU_V2_MAGIC);
    wr_u32(buf + 4, ASI_MCU_V2_VERSION);
    wr_u32(buf + 8, 1u);
    wr_u32(buf + 12, 0u);
    wr_u32(buf + 16, 1u);
    wr_u64(buf + 24, (uint64_t)total_sz);
    wr_u64(buf + 32, 64u);

    /* Weights Section */
    uint8_t *ws = buf + sec_off;
    wr_u32(ws + 0, 4u);
    wr_u32(ws + 4, 0u);
    wr_u64(ws + 8, (uint64_t)w_hdr);

    uint8_t *te = ws + 16u;
    uint8_t *blob = ws + w_hdr;
    size_t off = 0u;

    const char *names[4] = {"fc0.weight", "fc0.bias", "fc1.weight", "fc1.bias"};
    uint64_t d0[4] = {BENCH_IN_DIM, BENCH_HID_DIM, BENCH_HID_DIM, BENCH_OUT_DIM};
    uint64_t d1[4] = {BENCH_HID_DIM, 1u, BENCH_OUT_DIM, 1u};
    size_t szs[4] = {sz_fc0_w, sz_fc0_b, sz_fc1_w, sz_fc1_b};

    for (int i = 0; i < 4; i++) {
        uint8_t *e = te + (size_t)i * 80u;
        memcpy(e, names[i], strlen(names[i]));
        wr_u32(e + 40, ASI_MCU_QUANT_F32);
        wr_u32(e + 44, 1u);
        wr_u64(e + 48, d0[i]);
        wr_u64(e + 56, d1[i]);
        wr_u64(e + 64, (uint64_t)off);
        wr_u64(e + 72, (uint64_t)szs[i]);
        for (size_t k = 0u; k < szs[i] / 4u; k++) {
            float v = (float)((int)(k % 17u) - 8) * 0.01f;
            wr_f32(blob + off + k * 4u, v);
        }
        off += szs[i];
    }

    uint64_t crc = asi_mcu_crc64(ws, w_sec_sz);
    uint8_t *se = buf + 64u;
    wr_u32(se + 0, ASI_MCU_SEC_WEIGHTS);
    wr_u32(se + 4, 0u);
    wr_u64(se + 8, (uint64_t)sec_off);
    wr_u64(se + 16, (uint64_t)w_sec_sz);
    wr_u64(se + 24, crc);

    *out_buf = buf;
    return total_sz;
}

typedef struct __attribute__((aligned(4096))) {
    uint64_t step_id;
    uint64_t magic;
    uint8_t  data[ANCHOR_BYTES];
} Exp9AnchorSlot;

static uint8_t g_eval_arena_mem[16384] __attribute__((aligned(64)));
static Exp9AnchorSlot g_anchor_live;
static Exp9AnchorSlot g_anchor_snap;

int main(void)
{
    double tsc_ghz = calibrate_tsc_ghz();
    printf("[EXP9] TSC calibrated: %.4f GHz | BENCH_ITERS=%u\n", tsc_ghz, BENCH_ITERS);

    uint8_t *cart_raw = NULL;
    size_t cart_sz = build_bench_cartridge(&cart_raw);
    if (cart_sz == 0u) {
        fprintf(stderr, "Failed to build benchmark cartridge\n");
        return 1;
    }
    printf("[EXP9] Cartridge size: %zu bytes (%.2f MiB, 4 KiB-aligned)\n",
           cart_sz, (double)cart_sz / (1024.0 * 1024.0));

    const char *tmp_path = "/tmp/exp9_bench_cart.asi";
    int fd = open(tmp_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) {
        perror("open");
        free(cart_raw);
        return 1;
    }
    ssize_t wr = write(fd, cart_raw, cart_sz);
    if (wr != (ssize_t)cart_sz) {
        perror("write");
        close(fd);
        free(cart_raw);
        return 1;
    }
    fsync(fd);

    static float in_vec[BENCH_IN_DIM];
    static float out_vec[BENCH_OUT_DIM];
    for (uint32_t i = 0u; i < BENCH_IN_DIM; i++) {
        in_vec[i] = (float)((int)(i % 13u) - 6) * 0.05f;
    }

    uint64_t samples[BENCH_ITERS];
    AsiMcuArena arena;
    asi_mcu_arena_init(&arena, g_eval_arena_mem, sizeof(g_eval_arena_mem));

    /* 1. Cold file-backed mmap (first-touch page faults per iteration) */
    {
        for (uint32_t it = 0u; it < 16u; it++) {
            uint8_t *p = (uint8_t *)mmap(NULL, cart_sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { perror("mmap cold"); return 1; }
            uint64_t t0 = rdtsc_start();
            AsiMcuCart c;
            AsiMcuWeights w;
            asi_mcu_cart_open_mem(p, cart_sz, 0, &c);
            asi_mcu_weights_open(&c, &w);
            asi_mcu_eval_mlp_cart(&w, &arena, in_vec, BENCH_IN_DIM, 2u,
                                  ASI_MCU_ACT_RELU, 1u, out_vec, BENCH_OUT_DIM);
            uint64_t t1 = rdtsc_end();
            samples[it] = t1 - t0;
            munmap(p, cart_sz);
        }
        print_percentiles("1. Cold file mmap (n=16)", samples, 16u, tsc_ghz);
    }

    /* 2. Warm mmap + MADV_HUGEPAGE */
    {
        uint8_t *p = (uint8_t *)mmap(NULL, cart_sz, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap thp"); return 1; }
        madvise(p, cart_sz, MADV_HUGEPAGE);
        memcpy(p, cart_raw, cart_sz);
        AsiMcuCart c;
        AsiMcuWeights w;
        asi_mcu_cart_open_mem(p, cart_sz, 1, &c);
        asi_mcu_weights_open(&c, &w);
        /* Warmup */
        asi_mcu_eval_mlp_cart(&w, &arena, in_vec, BENCH_IN_DIM, 2u,
                              ASI_MCU_ACT_RELU, 1u, out_vec, BENCH_OUT_DIM);

        for (uint32_t it = 0u; it < BENCH_ITERS; it++) {
            uint64_t t0 = rdtsc_start();
            asi_mcu_eval_mlp_cart(&w, &arena, in_vec, BENCH_IN_DIM, 2u,
                                  ASI_MCU_ACT_RELU, 1u, out_vec, BENCH_OUT_DIM);
            uint64_t t1 = rdtsc_end();
            samples[it] = t1 - t0;
        }
        print_percentiles("2. Warm mmap + MADV_HUGEPAGE", samples, BENCH_ITERS, tsc_ghz);
        munmap(p, cart_sz);
    }

    /* 3. Pre-faulted contiguous physical-style static arena (MAP_POPULATE + mlock) */
    {
        uint8_t *p = (uint8_t *)mmap(NULL, cart_sz, PROT_READ,
                                     MAP_PRIVATE | MAP_POPULATE, fd, 0);
        if (p == MAP_FAILED) { perror("mmap populate"); return 1; }
        int locked = (mlock(p, cart_sz) == 0);
        AsiMcuCart c;
        AsiMcuWeights w;
        asi_mcu_cart_open_mem(p, cart_sz, 1, &c);
        asi_mcu_weights_open(&c, &w);
        /* Warmup */
        asi_mcu_eval_mlp_cart(&w, &arena, in_vec, BENCH_IN_DIM, 2u,
                              ASI_MCU_ACT_RELU, 1u, out_vec, BENCH_OUT_DIM);

        for (uint32_t it = 0u; it < BENCH_ITERS; it++) {
            uint64_t t0 = rdtsc_start();
            asi_mcu_eval_mlp_cart(&w, &arena, in_vec, BENCH_IN_DIM, 2u,
                                  ASI_MCU_ACT_RELU, 1u, out_vec, BENCH_OUT_DIM);
            uint64_t t1 = rdtsc_end();
            samples[it] = t1 - t0;
        }
        char label[48];
        snprintf(label, sizeof(label), "3. Phys Arena (POPULATE%s)", locked ? "+mlock" : "");
        print_percentiles(label, samples, BENCH_ITERS, tsc_ghz);
        if (locked) munlock(p, cart_sz);
        munmap(p, cart_sz);
    }

    /* 4. Exact Anchor state snapshot / restore cost in flat physical arena (zero malloc) */
    {
        static uint64_t snap_samples[ANCHOR_ITERS];
        static uint64_t rest_samples[ANCHOR_ITERS];
        g_anchor_live.magic = 0x414E4348ULL;
        g_anchor_live.step_id = 42u;
        for (size_t i = 0u; i < ANCHOR_BYTES; i++) {
            g_anchor_live.data[i] = (uint8_t)(i & 0xFFu);
        }

        for (uint32_t it = 0u; it < ANCHOR_ITERS; it++) {
            uint64_t t0 = rdtsc_start();
            asi_mcu_memcpy(&g_anchor_snap, &g_anchor_live, sizeof(Exp9AnchorSlot));
            uint64_t t1 = rdtsc_end();
            snap_samples[it] = t1 - t0;

            g_anchor_live.step_id++;

            uint64_t t2 = rdtsc_start();
            asi_mcu_memcpy(&g_anchor_live, &g_anchor_snap, sizeof(Exp9AnchorSlot));
            uint64_t t3 = rdtsc_end();
            rest_samples[it] = t3 - t2;
        }
        print_percentiles("4a. Anchor 64KiB Snapshot (0-malloc)", snap_samples, ANCHOR_ITERS, tsc_ghz);
        print_percentiles("4b. Anchor 64KiB Restore  (0-malloc)", rest_samples, ANCHOR_ITERS, tsc_ghz);
    }

    printf("[EXP9] Check out[0]=%.6f out[1]=%.6f\n", out_vec[0], out_vec[1]);

    close(fd);
    unlink(tmp_path);
    free(cart_raw);
    return 0;
}
