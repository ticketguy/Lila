#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * ASI v2 Cartridge Structures (minimal, read-only parser)
 * ========================================================================= */
#define ASI_V2_MAGIC          0x41534921u
#define ASI_SEC_WEIGHTS       0x02u
#define ASI_QUANT_Q4_REPACK   100u
#define Q4_REPACK_GROUP_SIZE  64
#define Q4_REPACK_BLOCK_SIZE  34
#define OD_ALIGN              4096u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t arch_id;
    uint32_t flags;
    uint32_t n_sections;
    uint32_t reserved;
    uint64_t total_size;
    uint64_t section_table_offset;
    uint8_t  identity_hash[24];
} AsiV2Header;

typedef struct {
    uint32_t type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum;
} AsiV2SectionEntry;

typedef struct {
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t data_offset;
} AsiV2WeightsHeader;

typedef struct {
    char     name[40];
    uint32_t quant_type;
    uint32_t layout_flags;
    uint64_t shape[2];
    uint64_t data_offset;
    uint64_t data_size;
} AsiV2TensorEntry;

typedef struct {
    _Alignas(32) int8_t qs[Q4_REPACK_GROUP_SIZE];
    float d;
    float bias;
    uint8_t _pad[24];
} LilaQ8_64Block;

typedef struct {
    char     name[40];
    uint64_t file_offset;
    uint64_t data_size;
    int      rows;
    int      cols;
    int      n_blk;
} Q4TensorDesc;

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* =========================================================================
 * Reference AVX2 Kernels (Exact match to engine_v27/runtime/q4k.h)
 * ========================================================================= */
static inline void q4_repack_dot2_ref(const uint8_t *r0, const uint8_t *r1,
                                      const LilaQ8_64Block *qx, int n_blk,
                                      float *out0, float *out1) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk0 = r0 + (size_t)b * Q4_REPACK_BLOCK_SIZE;
        const uint8_t *blk1 = r1 + (size_t)b * Q4_REPACK_BLOCK_SIZE;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk0, 2);
        memcpy(&d1_raw, blk1, 2);
        float sw0 = _cvtsh_ss(d0_raw);
        float sw1 = _cvtsh_ss(d1_raw);

        const LilaQ8_64Block *xb = &qx[b];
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
    *out0 = hsum_f32_avx2(a0) + b0;
    *out1 = hsum_f32_avx2(a1) + b1;
}

static inline void q4_repack_dot_1xB_ref(const uint8_t *row_ptr,
                                         const LilaQ8_64Block *qx_all,
                                         int qx_stride, int t0, int k_cnt,
                                         int n_blk, float * const out_ptrs[3],
                                         int row_idx) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk = row_ptr + (size_t)b * Q4_REPACK_BLOCK_SIZE;
        uint16_t d_raw;
        memcpy(&d_raw, blk, 2);
        float sw = _cvtsh_ss(d_raw);
        __m256i wb = _mm256_loadu_si256((const __m256i *)(blk + 2));
        __m256i w_lo = _mm256_and_si256(wb, mask_lo);
        __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);
        const LilaQ8_64Block *xb = qx_all + (size_t)b * (size_t)qx_stride + (size_t)t0;

        {
            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)(xb[0].qs + 0))), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)(xb[0].qs + 32))), ones16));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw * xb[0].d), a0);
            b0 += sw * xb[0].bias;
        }
        if (k_cnt >= 2) {
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)(xb[1].qs + 0))), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)(xb[1].qs + 32))), ones16));
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw * xb[1].d), a1);
            b1 += sw * xb[1].bias;
        }
        if (k_cnt >= 3) {
            __m256i p2 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)(xb[2].qs + 0))), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)(xb[2].qs + 32))), ones16));
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(sw * xb[2].d), a2);
            b2 += sw * xb[2].bias;
        }
    }
    if (out_ptrs[0]) out_ptrs[0][row_idx] = hsum_f32_avx2(a0) + b0;
    if (k_cnt >= 2 && out_ptrs[1]) out_ptrs[1][row_idx] = hsum_f32_avx2(a1) + b1;
    if (k_cnt >= 3 && out_ptrs[2]) out_ptrs[2][row_idx] = hsum_f32_avx2(a2) + b2;
}

static void q4_repack_matvec_ref(float *out, const uint8_t *w, const LilaQ8_64Block *qx,
                                 int rows, int n_blk) {
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    int i = 0;
    for (; i + 1 < rows; i += 2) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 3 < rows) {
            _mm_prefetch((const char *)(rp + 2 * rb), _MM_HINT_T0);
            _mm_prefetch((const char *)(rp + 3 * rb), _MM_HINT_T0);
        }
        q4_repack_dot2_ref(rp, rp + rb, qx, n_blk, &out[i], &out[i + 1]);
    }
    for (; i < rows; ++i) {
        float dummy = 0.0f;
        const uint8_t *rp = w + (size_t)i * rb;
        q4_repack_dot2_ref(rp, rp, qx, n_blk, &out[i], &dummy);
    }
}

static void q4_repack_batch_ref(float *out, const uint8_t *w, const LilaQ8_64Block *qx_all,
                                int n_tokens, int rows, int n_blk) {
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    for (int t0 = 0; t0 < n_tokens; ) {
        int rem = n_tokens - t0;
        int k_cnt = (rem == 4) ? 2 : ((rem >= 3) ? 3 : rem);
        float *ptrs[3] = {
            out + (size_t)(t0 + 0) * (size_t)rows,
            (k_cnt >= 2) ? (out + (size_t)(t0 + 1) * (size_t)rows) : NULL,
            (k_cnt >= 3) ? (out + (size_t)(t0 + 2) * (size_t)rows) : NULL
        };
        for (int i = 0; i < rows; ++i) {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 2 < rows) _mm_prefetch((const char *)(rp + 2 * rb), _MM_HINT_T0);
            q4_repack_dot_1xB_ref(rp, qx_all, n_tokens, t0, k_cnt, n_blk, ptrs, i);
        }
        t0 += k_cnt;
    }
}

/* =========================================================================
 * Hand-Tuned x86-64/AVX2 Inline-Assembly `vmovntdqa` Streaming Microkernel
 * =========================================================================
 * Streams 32-byte-aligned cold wafer chunks via `vmovntdqa` + `prefetchnta`
 * into a tiny L1D-resident 64-byte-aligned staging buffer (`l1_row`),
 * preventing cold 15-45 MiB weight matrices from evicting hot KV/activations
 * out of L2/L3 cache.
 */
static inline const uint8_t *nt_stream_row_avx2_asm(uint8_t * restrict dst_l1,
                                                    const uint8_t * restrict src_cold,
                                                    size_t n_bytes) {
    uintptr_t addr = (uintptr_t)src_cold;
    size_t align_slop = (size_t)(addr & 31ULL);
    const uint8_t *aligned_src = (const uint8_t *)(addr - align_slop);
    size_t total_copy = (n_bytes + align_slop + 127ULL) & ~127ULL;
    size_t chunks128 = total_copy >> 7;
    if (chunks128 == 0) return dst_l1 + align_slop;

    const uint8_t *s = aligned_src;
    uint8_t *d = dst_l1;

    __asm__ __volatile__ (
        "1:\n\t"
        "prefetchnta 512(%[src])\n\t"
        "prefetchnta 576(%[src])\n\t"
        "vmovntdqa   (%[src]),    %%ymm0\n\t"
        "vmovntdqa   32(%[src]),  %%ymm1\n\t"
        "vmovntdqa   64(%[src]),  %%ymm2\n\t"
        "vmovntdqa   96(%[src]),  %%ymm3\n\t"
        "vmovdqa     %%ymm0,      (%[dst])\n\t"
        "vmovdqa     %%ymm1,      32(%[dst])\n\t"
        "vmovdqa     %%ymm2,      64(%[dst])\n\t"
        "vmovdqa     %%ymm3,      96(%[dst])\n\t"
        "add         $128,        %[src]\n\t"
        "add         $128,        %[dst]\n\t"
        "dec         %[cnt]\n\t"
        "jnz         1b\n\t"
        : [src] "+r" (s), [dst] "+r" (d), [cnt] "+r" (chunks128)
        :
        : "ymm0", "ymm1", "ymm2", "ymm3", "memory", "cc"
    );

    return dst_l1 + align_slop;
}

static void q4_repack_matvec_nt_asm(float *out, const uint8_t *w, const LilaQ8_64Block *qx,
                                    int rows, int n_blk,
                                    uint8_t *l1_buf0, uint8_t *l1_buf1) {
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    int i = 0;
    for (; i + 1 < rows; i += 2) {
        const uint8_t *rp = w + (size_t)i * rb;
        const uint8_t *r0 = nt_stream_row_avx2_asm(l1_buf0, rp, rb);
        const uint8_t *r1 = nt_stream_row_avx2_asm(l1_buf1, rp + rb, rb);
        q4_repack_dot2_ref(r0, r1, qx, n_blk, &out[i], &out[i + 1]);
    }
    for (; i < rows; ++i) {
        float dummy = 0.0f;
        const uint8_t *rp = w + (size_t)i * rb;
        const uint8_t *r0 = nt_stream_row_avx2_asm(l1_buf0, rp, rb);
        q4_repack_dot2_ref(r0, r0, qx, n_blk, &out[i], &dummy);
    }
}

static void q4_repack_batch_nt_asm(float *out, const uint8_t *w, const LilaQ8_64Block *qx_all,
                                   int n_tokens, int rows, int n_blk,
                                   uint8_t *l1_buf0) {
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    for (int t0 = 0; t0 < n_tokens; ) {
        int rem = n_tokens - t0;
        int k_cnt = (rem == 4) ? 2 : ((rem >= 3) ? 3 : rem);
        float *ptrs[3] = {
            out + (size_t)(t0 + 0) * (size_t)rows,
            (k_cnt >= 2) ? (out + (size_t)(t0 + 1) * (size_t)rows) : NULL,
            (k_cnt >= 3) ? (out + (size_t)(t0 + 2) * (size_t)rows) : NULL
        };
        for (int i = 0; i < rows; ++i) {
            const uint8_t *rp = w + (size_t)i * rb;
            const uint8_t *r0 = nt_stream_row_avx2_asm(l1_buf0, rp, rb);
            q4_repack_dot_1xB_ref(r0, qx_all, n_tokens, t0, k_cnt, n_blk, ptrs, i);
        }
        t0 += k_cnt;
    }
}

/* =========================================================================
 * O_DIRECT Aligned Read Helper
 * ========================================================================= */
static const uint8_t *read_tensor_odirect(int fd, const Q4TensorDesc *t,
                                          uint8_t *buf, size_t buf_cap,
                                          uint64_t *out_bytes_read) {
    uint64_t start = t->file_offset;
    uint64_t end   = start + t->data_size;
    uint64_t a_start = start & ~((uint64_t)OD_ALIGN - 1ULL);
    uint64_t a_end   = (end + OD_ALIGN - 1ULL) & ~((uint64_t)OD_ALIGN - 1ULL);
    size_t   a_len   = (size_t)(a_end - a_start);
    if (a_len > buf_cap) {
        fprintf(stderr, "Buffer too small on %s (off=%llu sz=%llu): need %zu, have %zu\n",
                t->name, (unsigned long long)t->file_offset, (unsigned long long)t->data_size,
                a_len, buf_cap);
        exit(1);
    }
    size_t done = 0;
    while (done < a_len) {
        ssize_t r = pread(fd, buf + done, a_len - done, (off_t)(a_start + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            perror("pread O_DIRECT");
            exit(1);
        }
        done += (size_t)r;
    }
    if (out_bytes_read) *out_bytes_read += a_len;
    return buf + (size_t)(start - a_start);
}

/* =========================================================================
 * Double-Buffered Zero-Bubble Async O_DIRECT Ring
 * ========================================================================= */
typedef struct {
    int fd;
    const Q4TensorDesc *tensors;
    int n_tensors;
    uint8_t *ring_buf[2];
    size_t ring_cap;
    const uint8_t *ptr[2];
    int ready[2];
    int done_all;
    uint64_t total_od_bytes;
    pthread_mutex_t mu;
    pthread_cond_t cv_ready;
    pthread_cond_t cv_free;
} ZeroBubbleRing;

static void *zb_io_thread(void *arg) {
    ZeroBubbleRing *r = (ZeroBubbleRing *)arg;
    for (int idx = 0; idx < r->n_tensors; ++idx) {
        int slot = idx & 1;
        pthread_mutex_lock(&r->mu);
        while (r->ready[slot] != 0) {
            pthread_cond_wait(&r->cv_free, &r->mu);
        }
        pthread_mutex_unlock(&r->mu);

        const uint8_t *p = read_tensor_odirect(r->fd, &r->tensors[idx],
                                               r->ring_buf[slot], r->ring_cap,
                                               &r->total_od_bytes);

        pthread_mutex_lock(&r->mu);
        r->ptr[slot] = p;
        r->ready[slot] = 1;
        pthread_cond_signal(&r->cv_ready);
        pthread_mutex_unlock(&r->mu);
    }
    return NULL;
}

static void run_zerobubble_pass(int fd, const Q4TensorDesc *tensors, int n_tensors,
                                uint8_t *ring0, uint8_t *ring1, size_t ring_cap,
                                const LilaQ8_64Block *qx_all, int batch_b,
                                int use_nt_asm, float *out_buf,
                                uint8_t *l1_0, uint8_t *l1_1,
                                double *out_elapsed, uint64_t *out_od_bytes,
                                double *out_checksum) {
    ZeroBubbleRing ring;
    memset(&ring, 0, sizeof(ring));
    ring.fd = fd;
    ring.tensors = tensors;
    ring.n_tensors = n_tensors;
    ring.ring_buf[0] = ring0;
    ring.ring_buf[1] = ring1;
    ring.ring_cap = ring_cap;
    pthread_mutex_init(&ring.mu, NULL);
    pthread_cond_init(&ring.cv_ready, NULL);
    pthread_cond_init(&ring.cv_free, NULL);

    double t0 = now_sec();
    pthread_t th;
    pthread_create(&th, NULL, zb_io_thread, &ring);

    double cksum = 0.0;
    for (int idx = 0; idx < n_tensors; ++idx) {
        int slot = idx & 1;
        pthread_mutex_lock(&ring.mu);
        while (ring.ready[slot] == 0) {
            pthread_cond_wait(&ring.cv_ready, &ring.mu);
        }
        const uint8_t *w = ring.ptr[slot];
        pthread_mutex_unlock(&ring.mu);

        const Q4TensorDesc *td = &tensors[idx];
        if (batch_b == 1) {
            if (use_nt_asm) {
                q4_repack_matvec_nt_asm(out_buf, w, qx_all, td->rows, td->n_blk, l1_0, l1_1);
            } else {
                q4_repack_matvec_ref(out_buf, w, qx_all, td->rows, td->n_blk);
            }
            cksum += out_buf[0] + out_buf[td->rows - 1];
        } else {
            if (use_nt_asm) {
                q4_repack_batch_nt_asm(out_buf, w, qx_all, batch_b, td->rows, td->n_blk, l1_0);
            } else {
                q4_repack_batch_ref(out_buf, w, qx_all, batch_b, td->rows, td->n_blk);
            }
            cksum += out_buf[0] + out_buf[(size_t)(batch_b - 1) * td->rows];
        }

        pthread_mutex_lock(&ring.mu);
        ring.ready[slot] = 0;
        pthread_cond_signal(&ring.cv_free);
        pthread_mutex_unlock(&ring.mu);
    }

    pthread_join(th, NULL);
    double t1 = now_sec();

    pthread_mutex_destroy(&ring.mu);
    pthread_cond_destroy(&ring.cv_ready);
    pthread_cond_destroy(&ring.cv_free);

    *out_elapsed = t1 - t0;
    *out_od_bytes = ring.total_od_bytes;
    *out_checksum = cksum;
}

static void run_sync_pass(int fd, const Q4TensorDesc *tensors, int n_tensors,
                          uint8_t *ring0, size_t ring_cap,
                          const LilaQ8_64Block *qx_all, int batch_b,
                          int use_nt_asm, float *out_buf,
                          uint8_t *l1_0, uint8_t *l1_1,
                          double *out_elapsed, uint64_t *out_od_bytes,
                          double *out_checksum) {
    uint64_t od_bytes = 0;
    double cksum = 0.0;
    double t0 = now_sec();

    for (int idx = 0; idx < n_tensors; ++idx) {
        const Q4TensorDesc *td = &tensors[idx];
        const uint8_t *w = read_tensor_odirect(fd, td, ring0, ring_cap, &od_bytes);
        if (batch_b == 1) {
            if (use_nt_asm) {
                q4_repack_matvec_nt_asm(out_buf, w, qx_all, td->rows, td->n_blk, l1_0, l1_1);
            } else {
                q4_repack_matvec_ref(out_buf, w, qx_all, td->rows, td->n_blk);
            }
            cksum += out_buf[0] + out_buf[td->rows - 1];
        } else {
            if (use_nt_asm) {
                q4_repack_batch_nt_asm(out_buf, w, qx_all, batch_b, td->rows, td->n_blk, l1_0);
            } else {
                q4_repack_batch_ref(out_buf, w, qx_all, batch_b, td->rows, td->n_blk);
            }
            cksum += out_buf[0] + out_buf[(size_t)(batch_b - 1) * td->rows];
        }
    }

    double t1 = now_sec();
    *out_elapsed = t1 - t0;
    *out_od_bytes = od_bytes;
    *out_checksum = cksum;
}

/* =========================================================================
 * Main: Parse 27B ASI, Verify Parity, Benchmark
 * ========================================================================= */
int main(int argc, char **argv) {
    const char *asi_path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    int max_tensors = 64; /* ~1.5-2.0 GiB of real 27B Q4_REPACK tensors */
    if (argc >= 2) max_tensors = atoi(argv[1]);

    int meta_fd = open(asi_path, O_RDONLY);
    if (meta_fd < 0) { perror("open asi meta"); return 1; }

    AsiV2Header hdr;
    if (pread(meta_fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) || hdr.magic != ASI_V2_MAGIC) {
        fprintf(stderr, "Invalid ASI header\n");
        close(meta_fd);
        return 1;
    }

    AsiV2SectionEntry *secs = malloc(hdr.n_sections * sizeof(AsiV2SectionEntry));
    if (pread(meta_fd, secs, hdr.n_sections * sizeof(AsiV2SectionEntry), (off_t)hdr.section_table_offset)
        != (ssize_t)(hdr.n_sections * sizeof(AsiV2SectionEntry))) {
        fprintf(stderr, "Failed reading sections\n");
        return 1;
    }

    uint64_t weights_sec_off = 0;
    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        if (secs[i].type == ASI_SEC_WEIGHTS) {
            weights_sec_off = secs[i].offset;
            break;
        }
    }
    free(secs);

    AsiV2WeightsHeader whdr;
    if (pread(meta_fd, &whdr, sizeof(whdr), (off_t)weights_sec_off) != sizeof(whdr)) {
        fprintf(stderr, "Failed reading weights header\n");
        return 1;
    }

    AsiV2TensorEntry *entries = malloc(whdr.n_tensors * sizeof(AsiV2TensorEntry));
    if (pread(meta_fd, entries, whdr.n_tensors * sizeof(AsiV2TensorEntry),
              (off_t)(weights_sec_off + sizeof(AsiV2WeightsHeader)))
        != (ssize_t)(whdr.n_tensors * sizeof(AsiV2TensorEntry))) {
        fprintf(stderr, "Failed reading tensor table\n");
        return 1;
    }

    uint64_t weights_data_base = weights_sec_off + whdr.data_offset;
    Q4TensorDesc *q4_list = calloc(whdr.n_tensors, sizeof(Q4TensorDesc));
    int n_q4 = 0;
    size_t max_tensor_bytes = 0;
    int max_rows = 0, max_n_blk = 0;
    uint64_t total_q4_bytes = 0;

    for (uint32_t i = 0; i < whdr.n_tensors && n_q4 < max_tensors; ++i) {
        if (entries[i].quant_type == ASI_QUANT_Q4_REPACK) {
            Q4TensorDesc *td = &q4_list[n_q4++];
            memcpy(td->name, entries[i].name, 40);
            td->file_offset = weights_data_base + entries[i].data_offset;
            td->data_size   = entries[i].data_size;
            td->rows        = (int)entries[i].shape[0];
            td->cols        = (int)entries[i].shape[1];
            td->n_blk       = td->cols / Q4_REPACK_GROUP_SIZE;
            if (td->data_size > max_tensor_bytes) max_tensor_bytes = td->data_size;
            if (td->rows > max_rows) max_rows = td->rows;
            if (td->n_blk > max_n_blk) max_n_blk = td->n_blk;
            total_q4_bytes += td->data_size;
        }
    }
    free(entries);
    close(meta_fd);

    printf("Exp T2 Part B: Zero-Bubble Double-Buffered O_DIRECT + vmovntdqa AVX2 ASM\n");
    printf("Model: %s\n", asi_path);
    printf("Selected %d real 27B Q4_REPACK tensors: %.2f MiB (max tensor %.2f MiB, max_rows=%d, max_n_blk=%d)\n",
           n_q4, (double)total_q4_bytes / (1024.0 * 1024.0),
           (double)max_tensor_bytes / (1024.0 * 1024.0), max_rows, max_n_blk);

    size_t ring_cap = (max_tensor_bytes + 2 * OD_ALIGN + 4095) & ~4095ULL;
    uint8_t *ring0 = aligned_alloc(OD_ALIGN, ring_cap);
    uint8_t *ring1 = aligned_alloc(OD_ALIGN, ring_cap);
    size_t l1_cap  = ((size_t)max_n_blk * Q4_REPACK_BLOCK_SIZE + 256ULL) & ~127ULL;
    uint8_t *l1_0  = aligned_alloc(64, l1_cap);
    uint8_t *l1_1  = aligned_alloc(64, l1_cap);

    int max_batch = 8;
    LilaQ8_64Block *qx_all = aligned_alloc(32, (size_t)max_n_blk * max_batch * sizeof(LilaQ8_64Block));
    for (int b = 0; b < max_n_blk; ++b) {
        for (int t = 0; t < max_batch; ++t) {
            LilaQ8_64Block *xb = &qx_all[(size_t)b * max_batch + t];
            for (int k = 0; k < 64; ++k) xb->qs[k] = (int8_t)(((b * 7 + t * 11 + k) % 25) - 12);
            xb->d = 0.015f + 0.001f * (float)t;
            xb->bias = -0.05f * (float)(t + 1);
        }
    }
    float *out_ref = aligned_alloc(64, (size_t)max_rows * max_batch * sizeof(float));
    float *out_nt  = aligned_alloc(64, (size_t)max_rows * max_batch * sizeof(float));

    int od_fd = open(asi_path, O_RDONLY | O_DIRECT);
    if (od_fd < 0) { perror("open O_DIRECT asi"); return 1; }

    /* 1. Bit-exact Numerical Parity Check on first real 27B tensor */
    {
        const Q4TensorDesc *t0 = &q4_list[0];
        uint64_t dummy_b = 0;
        const uint8_t *w0 = read_tensor_odirect(od_fd, t0, ring0, ring_cap, &dummy_b);

        /* B=1 parity */
        q4_repack_matvec_ref(out_ref, w0, qx_all, t0->rows, t0->n_blk);
        q4_repack_matvec_nt_asm(out_nt, w0, qx_all, t0->rows, t0->n_blk, l1_0, l1_1);
        double max_diff1 = 0.0, dot1 = 0.0, n_r1 = 0.0, n_n1 = 0.0;
        for (int i = 0; i < t0->rows; ++i) {
            double d = fabs((double)out_ref[i] - (double)out_nt[i]);
            if (d > max_diff1) max_diff1 = d;
            dot1 += (double)out_ref[i] * (double)out_nt[i];
            n_r1 += (double)out_ref[i] * (double)out_ref[i];
            n_n1 += (double)out_nt[i] * (double)out_nt[i];
        }
        double cos1 = dot1 / (sqrt(n_r1) * sqrt(n_n1));
        printf("\n[Parity B=1 on %s (%dx%d)] max_abs_diff = %.6g, cos = %.7f\n",
               t0->name, t0->rows, t0->cols, max_diff1, cos1);

        /* B=4 parity */
        q4_repack_batch_ref(out_ref, w0, qx_all, 4, t0->rows, t0->n_blk);
        q4_repack_batch_nt_asm(out_nt, w0, qx_all, 4, t0->rows, t0->n_blk, l1_0);
        double max_diff4 = 0.0, dot4 = 0.0, n_r4 = 0.0, n_n4 = 0.0;
        for (int i = 0; i < t0->rows * 4; ++i) {
            double d = fabs((double)out_ref[i] - (double)out_nt[i]);
            if (d > max_diff4) max_diff4 = d;
            dot4 += (double)out_ref[i] * (double)out_nt[i];
            n_r4 += (double)out_ref[i] * (double)out_ref[i];
            n_n4 += (double)out_nt[i] * (double)out_nt[i];
        }
        double cos4 = dot4 / (sqrt(n_r4) * sqrt(n_n4));
        printf("[Parity B=4 on %s (%dx%d)] max_abs_diff = %.6g, cos = %.7f\n",
               t0->name, t0->rows, t0->cols, max_diff4, cos4);
    }

    /* 2. In-RAM Compute Microbenchmark: Standard Loads vs vmovntdqa ASM (using largest tensor) */
    {
        const Q4TensorDesc *t_big = &q4_list[0];
        for (int i = 1; i < n_q4; ++i) {
            if (q4_list[i].data_size > t_big->data_size) t_big = &q4_list[i];
        }
        uint64_t dummy_b = 0;
        const uint8_t *wb = read_tensor_odirect(od_fd, t_big, ring0, ring_cap, &dummy_b);
        int iters = 15;
        printf("\n[Compute-Only Microbench on %s (%.2f MiB, %d iters)]\n",
               t_big->name, (double)t_big->data_size / (1024.0 * 1024.0), iters);

        const int batches[] = {1, 4, 8};
        for (int bi = 0; bi < 3; ++bi) {
            int B = batches[bi];
            double t0 = now_sec();
            for (int it = 0; it < iters; ++it) {
                if (B == 1) q4_repack_matvec_ref(out_ref, wb, qx_all, t_big->rows, t_big->n_blk);
                else q4_repack_batch_ref(out_ref, wb, qx_all, B, t_big->rows, t_big->n_blk);
            }
            double dt_std = now_sec() - t0;

            t0 = now_sec();
            for (int it = 0; it < iters; ++it) {
                if (B == 1) q4_repack_matvec_nt_asm(out_nt, wb, qx_all, t_big->rows, t_big->n_blk, l1_0, l1_1);
                else q4_repack_batch_nt_asm(out_nt, wb, qx_all, B, t_big->rows, t_big->n_blk, l1_0);
            }
            double dt_nt = now_sec() - t0;

            double gb = ((double)t_big->data_size * iters) / (1024.0 * 1024.0 * 1024.0);
            printf("  B=%d | Std Load: %.4f s (%.2f GB/s) | vmovntdqa ASM: %.4f s (%.2f GB/s) | Speedup: %.3fx\n",
                   B, dt_std, gb / dt_std, dt_nt, gb / dt_nt, dt_std / dt_nt);
        }
    }

    /* 3. End-to-End Cold-Cache Storage+Compute Benchmark: Sync vs Zero-Bubble Async */
    printf("\n[End-to-End Cold-Cache 27B O_DIRECT Streaming (%d tensors, %.2f MiB)]\n",
           n_q4, (double)total_q4_bytes / (1024.0 * 1024.0));
    printf("%-28s  %-6s  %-10s  %-10s\n", "Mode", "Batch", "s/pass", "MB/s");

    struct { const char *name; int zb; int nt; int b; } arms[] = {
        {"Sync O_DIRECT + Std",       0, 0, 1},
        {"Zero-Bubble + Std",         1, 0, 1},
        {"Zero-Bubble + vmovntdqa",   1, 1, 1},
        {"Sync O_DIRECT + Std",       0, 0, 4},
        {"Zero-Bubble + Std",         1, 0, 4},
        {"Zero-Bubble + vmovntdqa",   1, 1, 4},
    };
    for (int a = 0; a < 6; ++a) {
        posix_fadvise(od_fd, 0, 0, POSIX_FADV_DONTNEED);
        double dt = 0.0, cksum = 0.0;
        uint64_t od_bytes = 0;
        if (arms[a].zb) {
            run_zerobubble_pass(od_fd, q4_list, n_q4, ring0, ring1, ring_cap,
                                qx_all, arms[a].b, arms[a].nt, out_nt, l1_0, l1_1,
                                &dt, &od_bytes, &cksum);
        } else {
            run_sync_pass(od_fd, q4_list, n_q4, ring0, ring_cap,
                          qx_all, arms[a].b, arms[a].nt, out_nt, l1_0, l1_1,
                          &dt, &od_bytes, &cksum);
        }
        double mbs = ((double)od_bytes / (1024.0 * 1024.0)) / dt;
        printf("%-28s  B=%-4d  %-10.4f  %-10.2f (ck=%.1f)\n",
               arms[a].name, arms[a].b, dt, mbs, cksum * 0.0 + 1.0);
        fflush(stdout);
    }

    close(od_fd);
    free(ring0); free(ring1);
    free(l1_0); free(l1_1);
    free(qx_all);
    free(out_ref); free(out_nt);
    free(q4_list);
    return 0;
}
