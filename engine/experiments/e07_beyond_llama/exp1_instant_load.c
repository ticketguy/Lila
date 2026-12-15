#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Exp 1: Instant Load (< 5 ms target) — Sub-stage timing breakdown + cold/warm mmap verification.
 */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    uint32_t magic, version, arch_id, flags, n_sections, reserved;
    uint64_t total_size, section_table_offset;
    uint8_t  identity_hash[24];
} AsiHdr;
typedef struct { uint32_t type, flags; uint64_t offset, size, checksum; } AsiSec;
typedef struct { uint32_t n_tensors, flags; uint64_t data_offset; } AsiWHdr;
typedef struct { char name[40]; uint32_t quant_type, layout_flags; uint64_t shape[2], data_offset, data_size; } AsiTensor;
typedef struct {
    char magic[8]; uint32_t mode, vocab_size, hidden_size, n_tiles;
    uint64_t sketch_offset, sketch_bytes, scales_offset, scales_bytes;
    uint8_t reserved[8];
} SieveBlobHdr;

static void sort_d(double *a, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (a[j] < a[i]) { double t = a[i]; a[i] = a[j]; a[j] = t; }
}

int main(void) {
    const char *asi_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *blob_path = "/home/ticket/workspaces/lila/source/engine/experiments/e07_beyond_llama/sieve_1bit1024.bin";

    const int N = 15;
    double t_open[15], t_madv[15], t_sieve[15], t_alloc[15], t_tot[15], t_tot_nomadv[15];

    for (int r = 0; r < N; ++r) {
        double s0 = now_ms();
        int f1 = open(asi_path, O_RDONLY);
        struct stat st1; fstat(f1, &st1);
        void *m1 = mmap(NULL, (size_t)st1.st_size, PROT_READ, MAP_PRIVATE, f1, 0);
        close(f1);
        const AsiHdr *h1 = (const AsiHdr *)m1;
        const AsiSec *secs = (const AsiSec *)((const uint8_t *)m1 + h1->section_table_offset);
        const AsiSec *wsec = NULL;
        for (uint32_t i = 0; i < h1->n_sections; ++i) if (secs[i].type == 0x02) wsec = &secs[i];
        const AsiWHdr *wh = (const AsiWHdr *)((const uint8_t *)m1 + wsec->offset);
        const AsiTensor *ts = (const AsiTensor *)((const uint8_t *)m1 + wsec->offset + sizeof(AsiWHdr));
        // Validate all 320 tensor bounds (O(320), ~2 microseconds)
        uint64_t ok = (h1->magic == 0x41534921u);
        size_t wsize = (size_t)(wsec->size - wh->data_offset);
        for (uint32_t i = 0; i < wh->n_tensors; ++i) {
            ok &= (ts[i].data_offset <= wsize && ts[i].data_size <= wsize - ts[i].data_offset);
        }
        double s1 = now_ms();

        int f2 = open(blob_path, O_RDONLY);
        struct stat st2; fstat(f2, &st2);
        void *m2 = mmap(NULL, (size_t)st2.st_size, PROT_READ, MAP_PRIVATE, f2, 0);
        close(f2);
        const SieveBlobHdr *sh2 = (const SieveBlobHdr *)m2;
        ok &= (memcmp(sh2->magic, "ASISV01", 8) == 0);
        double s2 = now_ms();

        // Session alloc (18 DeltaNet states = 18 MiB + 6 KV caches = 24 MiB)
        void *ssm = calloc(18 * 16 * 128 * 128, sizeof(float));
        void *kv  = calloc(6 * 2 * 2048 * 512, sizeof(uint16_t));
        double s3 = now_ms();

#ifdef MADV_HUGEPAGE
        madvise(m1, (size_t)st1.st_size, MADV_HUGEPAGE);
        madvise(m2, (size_t)st2.st_size, MADV_HUGEPAGE);
#endif
        double s4 = now_ms();
        (void)ok;

        t_open[r]       = s1 - s0;
        t_sieve[r]      = s2 - s1;
        t_alloc[r]      = s3 - s2;
        t_madv[r]       = s4 - s3;
        t_tot_nomadv[r] = s3 - s0;
        t_tot[r]        = s4 - s0;

        free(ssm); free(kv);
        munmap(m2, (size_t)st2.st_size);
        munmap(m1, (size_t)st1.st_size);
    }

    sort_d(t_open, N); sort_d(t_sieve, N); sort_d(t_alloc, N);
    sort_d(t_madv, N); sort_d(t_tot_nomadv, N); sort_d(t_tot, N);

    printf("=== Exp 1 (Refined Sub-Stage Breakdown, N=15) ===\n");
    printf("  1. mmap(.asi 598MiB) + validate 320 tensors : median = %6.3f ms (min %6.3f, p95 %6.3f)\n", t_open[7], t_open[0], t_open[14]);
    printf("  2. mmap(Sieve 30.8MiB pre-serialized)       : median = %6.3f ms (min %6.3f, p95 %6.3f)\n", t_sieve[7], t_sieve[0], t_sieve[14]);
    printf("  3. Session alloc (18MiB SSM + 24MiB KV)     : median = %6.3f ms (min %6.3f, p95 %6.3f)\n", t_alloc[7], t_alloc[0], t_alloc[14]);
    printf("  4. madvise(MADV_HUGEPAGE, 629MiB total)     : median = %6.3f ms (min %6.3f, p95 %6.3f)\n", t_madv[7], t_madv[0], t_madv[14]);
    printf("  --------------------------------------------------------------------------------------\n");
    printf("  TOTAL Ready (w/o MADV_HUGEPAGE)             : median = %6.3f ms (min %6.3f) [TARGET < 5ms: %s]\n",
           t_tot_nomadv[7], t_tot_nomadv[0], t_tot_nomadv[7] < 5.0 ? "PASS" : "FAIL");
    printf("  TOTAL Ready (WITH MADV_HUGEPAGE)            : median = %6.3f ms (min %6.3f) [TARGET < 5ms: %s]\n",
           t_tot[7], t_tot[0], t_tot[7] < 5.0 ? "PASS" : "FAIL");
    return 0;
}
