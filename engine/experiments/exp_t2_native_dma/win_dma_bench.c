#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FILE_SIZE_BYTES (512ULL * 1024ULL * 1024ULL)
#define TILE_SIZE_BYTES (256ULL * 1024ULL)
#define NUM_TILES       (FILE_SIZE_BYTES / TILE_SIZE_BYTES) /* 2048 tiles */
#define MAX_QD          32
#define Q4_REPACK_BLK   34

typedef struct {
    OVERLAPPED ov;
    uint8_t   *buf;
    uint32_t   slot_idx;
} IoSlot;

typedef struct {
    int8_t qs[64];
    float  d;
    float  bias;
    uint8_t _pad[24];
} Q8_64Block;

typedef struct {
    volatile LONG stop_flag;
    const uint8_t *w_buf;
    const Q8_64Block *qx;
    int n_rows;
    int n_blk;
    double checksum;
    uint64_t iters;
} ComputeCtx;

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

static DWORD WINAPI compute_worker(LPVOID arg) {
    ComputeCtx *ctx = (ComputeCtx *)arg;
    size_t row_bytes = (size_t)ctx->n_blk * Q4_REPACK_BLK;
    double acc = 0.0;
    uint64_t iters = 0;

    while (!ctx->stop_flag) {
        for (int i = 0; i + 1 < ctx->n_rows; i += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            const uint8_t *r0 = ctx->w_buf + (size_t)i * row_bytes;
            q4_repack_dot2_avx2(r0, r0 + row_bytes, ctx->qx, ctx->n_blk, &v0, &v1);
            acc += (double)(v0 + v1);
        }
        iters++;
    }
    ctx->checksum = acc;
    ctx->iters = iters;
    return 0;
}

static double now_sec(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
}

static int create_backing_file(const char *path) {
    HANDLE h = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "CreateFileA(write) failed: %lu\n", GetLastError());
        return -1;
    }

    size_t chunk_sz = 4ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)_aligned_malloc(chunk_sz, 4096);
    if (!buf) {
        CloseHandle(h);
        return -1;
    }
    for (size_t i = 0; i < chunk_sz; i += 4) {
        uint32_t v = (uint32_t)(i * 2654435761u ^ 0xA5A55A5Au);
        memcpy(buf + i, &v, 4);
    }

    size_t chunks = FILE_SIZE_BYTES / chunk_sz;
    for (size_t c = 0; c < chunks; ++c) {
        DWORD written = 0;
        if (!WriteFile(h, buf, (DWORD)chunk_sz, &written, NULL) || written != chunk_sz) {
            fprintf(stderr, "WriteFile failed at chunk %zu: %lu\n", c, GetLastError());
            _aligned_free(buf);
            CloseHandle(h);
            return -1;
        }
    }
    FlushFileBuffers(h);
    _aligned_free(buf);
    CloseHandle(h);
    return 0;
}

static double run_iocp_bench(HANDLE hFile, HANDLE hIocp, IoSlot *slots, int qd,
                             int sequential, uint64_t *out_bytes, double *out_elapsed) {
    uint64_t total_tiles = NUM_TILES; /* 512 MiB */
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint32_t prng = 0x12345678u;

    double t0 = now_sec();

    for (int s = 0; s < qd && submitted < total_tiles; ++s) {
        uint64_t tile_idx = submitted;
        if (!sequential) {
            prng ^= prng << 13; prng ^= prng >> 17; prng ^= prng << 5;
            tile_idx = prng % NUM_TILES;
        }
        uint64_t off = tile_idx * TILE_SIZE_BYTES;
        memset(&slots[s].ov, 0, sizeof(OVERLAPPED));
        slots[s].ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
        slots[s].ov.OffsetHigh = (DWORD)(off >> 32);

        BOOL ok = ReadFile(hFile, slots[s].buf, (DWORD)TILE_SIZE_BYTES, NULL, &slots[s].ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                fprintf(stderr, "ReadFile initial failed: %lu\n", err);
                return -1.0;
            }
        }
        submitted++;
    }

    while (completed < total_tiles) {
        DWORD bytes_xfer = 0;
        ULONG_PTR comp_key = 0;
        LPOVERLAPPED p_ov = NULL;
        BOOL ok = GetQueuedCompletionStatus(hIocp, &bytes_xfer, &comp_key, &p_ov, INFINITE);
        if (!ok || bytes_xfer != TILE_SIZE_BYTES) {
            fprintf(stderr, "GetQueuedCompletionStatus failed: ok=%d bytes=%lu err=%lu\n",
                    (int)ok, bytes_xfer, GetLastError());
            return -1.0;
        }
        completed++;

        if (submitted < total_tiles) {
            IoSlot *slot = (IoSlot *)p_ov; /* ov is first member */
            uint64_t tile_idx = submitted;
            if (!sequential) {
                prng ^= prng << 13; prng ^= prng >> 17; prng ^= prng << 5;
                tile_idx = prng % NUM_TILES;
            }
            uint64_t off = tile_idx * TILE_SIZE_BYTES;
            memset(&slot->ov, 0, sizeof(OVERLAPPED));
            slot->ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
            slot->ov.OffsetHigh = (DWORD)(off >> 32);

            BOOL r_ok = ReadFile(hFile, slot->buf, (DWORD)TILE_SIZE_BYTES, NULL, &slot->ov);
            if (!r_ok) {
                DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    fprintf(stderr, "ReadFile resubmit failed: %lu\n", err);
                    return -1.0;
                }
            }
            submitted++;
        }
    }

    double t1 = now_sec();
    double dt = t1 - t0;
    *out_bytes = completed * TILE_SIZE_BYTES;
    *out_elapsed = dt;
    return ((double)(*out_bytes) / (1024.0 * 1024.0)) / dt;
}

int main(void) {
    char temp_dir[MAX_PATH];
    char file_path[MAX_PATH];
    DWORD len = GetTempPathA(MAX_PATH, temp_dir);
    if (len == 0 || len >= MAX_PATH) {
        fprintf(stderr, "GetTempPathA failed\n");
        return 1;
    }
    snprintf(file_path, sizeof(file_path), "%sexp_t2_native_512m.bin", temp_dir);

    /* Pin main I/O thread to core 0 for clean comparison */
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << 0);

    printf("Exp T2 Part A: Native Windows FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP\n");
    printf("Backing file: %s (512 MiB, 256 KiB tiles)\n", file_path);

    double tc0 = now_sec();
    if (create_backing_file(file_path) != 0) {
        DeleteFileA(file_path);
        return 1;
    }
    double tc1 = now_sec();
    printf("Created & flushed 512 MiB backing file in %.3f s\n", tc1 - tc0);

    HANDLE hFile = CreateFileA(
        file_path,
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "CreateFileA(NO_BUFFERING|OVERLAPPED) failed: %lu\n", GetLastError());
        DeleteFileA(file_path);
        return 1;
    }

    HANDLE hIocp = CreateIoCompletionPort(hFile, NULL, 1, 1);
    if (!hIocp) {
        fprintf(stderr, "CreateIoCompletionPort failed: %lu\n", GetLastError());
        CloseHandle(hFile);
        DeleteFileA(file_path);
        return 1;
    }

    IoSlot slots[MAX_QD];
    memset(slots, 0, sizeof(slots));
    for (int i = 0; i < MAX_QD; ++i) {
        slots[i].slot_idx = (uint32_t)i;
        slots[i].buf = (uint8_t *)_aligned_malloc(TILE_SIZE_BYTES, 4096);
        if (!slots[i].buf) {
            fprintf(stderr, "_aligned_malloc failed\n");
            return 1;
        }
    }

    /* Setup concurrent AVX2 Q4_REPACK compute payload (H=5120 -> n_blk=80, 1024 rows = ~2.78 MiB) */
    const int n_blk = 80;
    const int n_rows = 1024;
    size_t w_bytes = (size_t)n_rows * (size_t)n_blk * Q4_REPACK_BLK;
    uint8_t *w_buf = (uint8_t *)_aligned_malloc(w_bytes, 4096);
    Q8_64Block *qx = (Q8_64Block *)_aligned_malloc((size_t)n_blk * sizeof(Q8_64Block), 32);
    for (size_t i = 0; i < w_bytes; ++i) w_buf[i] = (uint8_t)(i * 17u + 3u);
    for (int b = 0; b < n_blk; ++b) {
        uint16_t one_fp16 = 0x3C00; /* 1.0 */
        for (int r = 0; r < n_rows; ++r) {
            memcpy(w_buf + ((size_t)r * n_blk + b) * Q4_REPACK_BLK, &one_fp16, 2);
        }
        for (int k = 0; k < 64; ++k) qx[b].qs[k] = (int8_t)((k % 13) - 6);
        qx[b].d = 0.01f;
        qx[b].bias = -0.1f;
    }

    const int qds[] = {1, 4, 8, 16, 32};
    const int n_qds = (int)(sizeof(qds) / sizeof(qds[0]));

    printf("\n--- IDLE (Sequential 256 KiB IOCP) ---\n");
    printf("%-4s  %-12s  %-10s\n", "QD", "MB/s", "Elapsed(s)");
    for (int i = 0; i < n_qds; ++i) {
        uint64_t bytes = 0;
        double dt = 0.0;
        double mbs = run_iocp_bench(hFile, hIocp, slots, qds[i], 1, &bytes, &dt);
        printf("%-4d  %-12.2f  %-10.4f\n", qds[i], mbs, dt);
        fflush(stdout);
    }

    printf("\n--- CONCURRENT AVX2 Q4_REPACK COMPUTE (Core 2) + IOCP (Core 0) ---\n");
    printf("%-4s  %-12s  %-10s  %-12s\n", "QD", "MB/s", "Elapsed(s)", "ComputeIters");
    for (int i = 0; i < n_qds; ++i) {
        ComputeCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.stop_flag = 0;
        ctx.w_buf = w_buf;
        ctx.qx = qx;
        ctx.n_rows = n_rows;
        ctx.n_blk = n_blk;

        HANDLE hThread = CreateThread(NULL, 0, compute_worker, &ctx, 0, NULL);
        if (hThread) SetThreadAffinityMask(hThread, 1ULL << 2);

        uint64_t bytes = 0;
        double dt = 0.0;
        double mbs = run_iocp_bench(hFile, hIocp, slots, qds[i], 1, &bytes, &dt);

        InterlockedExchange(&ctx.stop_flag, 1);
        if (hThread) {
            WaitForSingleObject(hThread, INFINITE);
            CloseHandle(hThread);
        }
        printf("%-4d  %-12.2f  %-10.4f  %-12llu\n", qds[i], mbs, dt, (unsigned long long)ctx.iters);
        fflush(stdout);
    }

    _aligned_free(w_buf);
    _aligned_free(qx);
    for (int i = 0; i < MAX_QD; ++i) _aligned_free(slots[i].buf);
    CloseHandle(hIocp);
    CloseHandle(hFile);

    if (DeleteFileA(file_path)) {
        printf("\nCleaned up %s successfully.\n", file_path);
    } else {
        fprintf(stderr, "\nWARNING: DeleteFileA(%s) failed: %lu\n", file_path, GetLastError());
        return 1;
    }
    return 0;
}
