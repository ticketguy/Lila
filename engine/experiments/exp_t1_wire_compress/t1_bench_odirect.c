#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <aio.h>
#include <errno.h>

/* Reuse the exact codec from t1_rans_avx2.c by including or sharing */
#define ASI_V2_MAGIC        0x41534921u
#define ASI_SEC_WEIGHTS     0x02u
#define ASI_QUANT_Q4_REPACK 100u

#define Q4_BLK_BYTES 34u
#define WAFER_BYTES  (256u * 1024u)
#define WAFER_BLKS   (WAFER_BYTES / Q4_BLK_BYTES) /* 7710 */
#define WAFER_TAIL   (WAFER_BYTES % Q4_BLK_BYTES) /* 4 */

#define HUFF_MAX_BITS 11u
#define HUFF_LUT_SIZE (1u << HUFF_MAX_BITS)
#define HUFF_LUT_MASK (HUFF_LUT_SIZE - 1u)

#define NUM_WAFERS 1024u /* 256 MiB */
#define QD 16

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
    uint32_t magic;
    uint32_t raw_bytes;
    uint32_t comp_bytes;
    uint8_t  tail[4];
    uint32_t nib_stream_bytes[4];
    uint32_t shi_stream_bytes[4];
    uint16_t shi_n_syms;
    uint16_t pad;
    uint8_t  nib_len[256];
} __attribute__((packed)) WaferHuffHeader;

static void build_limited_huff_lengths(const uint32_t *counts, int n_syms, uint8_t *lens) {
    memset(lens, 0, (size_t)n_syms);
    int active[256], n_act = 0;
    for (int i = 0; i < n_syms; ++i) if (counts[i] > 0) active[n_act++] = i;
    if (n_act == 0) return;
    if (n_act == 1) { lens[active[0]] = 1; return; }

    uint64_t weight[512];
    int parent[512], used[512], n_nodes = n_act;
    for (int i = 0; i < n_act; ++i) {
        weight[i] = counts[active[i]]; parent[i] = -1; used[i] = 0;
    }
    for (int step = 0; step < n_act - 1; ++step) {
        int m1 = -1, m2 = -1;
        for (int i = 0; i < n_nodes; ++i) {
            if (used[i]) continue;
            if (m1 < 0 || weight[i] < weight[m1]) { m2 = m1; m1 = i; }
            else if (m2 < 0 || weight[i] < weight[m2]) { m2 = i; }
        }
        used[m1] = 1; used[m2] = 1;
        weight[n_nodes] = weight[m1] + weight[m2];
        parent[n_nodes] = -1; used[n_nodes] = 0;
        parent[m1] = n_nodes; parent[m2] = n_nodes;
        n_nodes++;
    }
    int overflow = 0;
    for (int i = 0; i < n_act; ++i) {
        int d = 0, cur = i;
        while (parent[cur] >= 0) { d++; cur = parent[cur]; }
        if (d > (int)HUFF_MAX_BITS) { d = (int)HUFF_MAX_BITS; overflow = 1; }
        lens[active[i]] = (uint8_t)d;
    }
    if (overflow) {
        uint32_t kraft = 0;
        for (int i = 0; i < n_act; ++i) kraft += 1u << (HUFF_MAX_BITS - lens[active[i]]);
        while (kraft > HUFF_LUT_SIZE) {
            for (int l = (int)HUFF_MAX_BITS - 1; l >= 1 && kraft > HUFF_LUT_SIZE; --l) {
                for (int i = 0; i < n_act && kraft > HUFF_LUT_SIZE; ++i) {
                    int s = active[i];
                    if (lens[s] == l) { lens[s]++; kraft -= 1u << (HUFF_MAX_BITS - l - 1); }
                }
            }
        }
        while (kraft < HUFF_LUT_SIZE) {
            int improved = 0;
            for (int l = 2; l <= (int)HUFF_MAX_BITS && kraft < HUFF_LUT_SIZE; ++l) {
                for (int i = 0; i < n_act && kraft < HUFF_LUT_SIZE; ++i) {
                    int s = active[i];
                    if (lens[s] == l) {
                        uint32_t add = 1u << (HUFF_MAX_BITS - l);
                        if (kraft + add <= HUFF_LUT_SIZE) { lens[s]--; kraft += add; improved = 1; }
                    }
                }
            }
            if (!improved) break;
        }
    }
}

static void build_canonical_codes(const uint8_t *lens, int n_syms, uint16_t *codes) {
    uint16_t bl_count[HUFF_MAX_BITS + 1] = {0};
    for (int i = 0; i < n_syms; ++i) if (lens[i] > 0) bl_count[lens[i]]++;
    uint16_t next_code[HUFF_MAX_BITS + 1] = {0}, code = 0;
    for (uint32_t bits = 1; bits <= HUFF_MAX_BITS; ++bits) {
        code = (uint16_t)((code + bl_count[bits - 1]) << 1);
        next_code[bits] = code;
    }
    for (int i = 0; i < n_syms; ++i) {
        uint8_t l = lens[i];
        if (l > 0) {
            uint16_t msb_code = next_code[l]++, rev = 0;
            for (uint8_t b = 0; b < l; ++b) rev |= (uint16_t)(((msb_code >> (l - 1 - b)) & 1u) << b);
            codes[i] = rev;
        } else codes[i] = 0;
    }
}

static void build_huff_lut(const uint8_t *lens, int n_syms, uint16_t *lut) {
    uint16_t codes[256];
    build_canonical_codes(lens, n_syms, codes);
    for (int s = 0; s < n_syms; ++s) {
        uint8_t l = lens[s];
        if (l == 0) continue;
        uint16_t val = (uint16_t)((uint16_t)s | ((uint16_t)l << 8));
        uint32_t step = 1u << l;
        for (uint32_t idx = codes[s]; idx < HUFF_LUT_SIZE; idx += step) lut[idx] = val;
    }
}

static size_t compress_wafer_huff(const uint8_t *raw, uint8_t *comp_out) {
    uint8_t slo[WAFER_BLKS], shi[WAFER_BLKS], nib_bytes[WAFER_BLKS * 32];
    uint32_t shi_cnt[256] = {0}, nib_cnt[256] = {0};

    for (uint32_t b = 0; b < WAFER_BLKS; ++b) {
        const uint8_t *blk = raw + (size_t)b * Q4_BLK_BYTES;
        slo[b] = blk[0];
        uint8_t h = blk[1];
        shi[b] = h;
        shi_cnt[h]++;
        uint8_t *dst = nib_bytes + (size_t)b * 32;
        memcpy(dst, blk + 2, 32);
        for (int i = 0; i < 32; ++i) nib_cnt[dst[i]]++;
    }

    WaferHuffHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = 0x31483154u;
    hdr.raw_bytes = WAFER_BYTES;
    memcpy(hdr.tail, raw + WAFER_BLKS * Q4_BLK_BYTES, WAFER_TAIL);

    uint8_t shi_len[256];
    build_limited_huff_lengths(shi_cnt, 256, shi_len);
    build_limited_huff_lengths(nib_cnt, 256, hdr.nib_len);

    uint16_t shi_codes[256], nib_codes[256];
    build_canonical_codes(shi_len, 256, shi_codes);
    build_canonical_codes(hdr.nib_len, 256, nib_codes);

    uint16_t shi_nz = 0;
    for (int i = 0; i < 256; ++i) if (shi_len[i] > 0) shi_nz++;
    hdr.shi_n_syms = shi_nz;

    uint8_t *wp = comp_out + sizeof(WaferHuffHeader);
    for (int i = 0; i < 256; ++i) {
        if (shi_len[i] > 0) { *wp++ = (uint8_t)i; *wp++ = shi_len[i]; }
    }
    memcpy(wp, slo, WAFER_BLKS);
    wp += WAFER_BLKS;

    uint8_t shi_tmp[4][4096];
    for (int k = 0; k < 4; ++k) {
        uint64_t bitbuf = 0; int bitpos = 0; size_t bytepos = 0;
        for (uint32_t idx = (uint32_t)k; idx < WAFER_BLKS; idx += 4) {
            uint8_t s = shi[idx];
            bitbuf |= ((uint64_t)shi_codes[s]) << bitpos;
            bitpos += shi_len[s];
            while (bitpos >= 8) { shi_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu); bitbuf >>= 8; bitpos -= 8; }
        }
        if (bitpos > 0) shi_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu);
        memset(shi_tmp[k] + bytepos, 0, 8);
        uint32_t out_b = (uint32_t)(bytepos + 8);
        hdr.shi_stream_bytes[k] = out_b;
        memcpy(wp, shi_tmp[k], out_b);
        wp += out_b;
    }

    uint8_t *nib_tmp = malloc(4 * 75000);
    for (int k = 0; k < 4; ++k) {
        uint8_t *buf = nib_tmp + (size_t)k * 75000;
        uint64_t bitbuf = 0; int bitpos = 0; size_t bytepos = 0;
        for (uint32_t idx = (uint32_t)k; idx < WAFER_BLKS * 32u; idx += 4) {
            uint8_t s = nib_bytes[idx];
            bitbuf |= ((uint64_t)nib_codes[s]) << bitpos;
            bitpos += hdr.nib_len[s];
            while (bitpos >= 8) { buf[bytepos++] = (uint8_t)(bitbuf & 0xFFu); bitbuf >>= 8; bitpos -= 8; }
        }
        if (bitpos > 0) buf[bytepos++] = (uint8_t)(bitbuf & 0xFFu);
        memset(buf + bytepos, 0, 8);
        uint32_t out_b = (uint32_t)(bytepos + 8);
        hdr.nib_stream_bytes[k] = out_b;
        memcpy(wp, buf, out_b);
        wp += out_b;
    }
    free(nib_tmp);

    hdr.comp_bytes = (uint32_t)(wp - comp_out);
    memcpy(comp_out, &hdr, sizeof(WaferHuffHeader));
    return hdr.comp_bytes;
}

static int decompress_wafer_huff_bmi2(const uint8_t *comp_in, uint8_t *raw_out) {
    WaferHuffHeader hdr;
    memcpy(&hdr, comp_in, sizeof(WaferHuffHeader));
    if (hdr.magic != 0x31483154u || hdr.raw_bytes != WAFER_BYTES) return -1;

    const uint8_t *rp = comp_in + sizeof(WaferHuffHeader);
    uint8_t shi_len[256] = {0};
    for (uint16_t i = 0; i < hdr.shi_n_syms; ++i) {
        uint8_t sym = *rp++;
        shi_len[sym] = *rp++;
    }
    const uint8_t *slo_ptr = rp;
    rp += WAFER_BLKS;

    const uint8_t *shi_p[4];
    for (int k = 0; k < 4; ++k) { shi_p[k] = rp; rp += hdr.shi_stream_bytes[k]; }
    const uint8_t *nib_p[4];
    for (int k = 0; k < 4; ++k) { nib_p[k] = rp; rp += hdr.nib_stream_bytes[k]; }

    uint16_t shi_lut[HUFF_LUT_SIZE];
    uint16_t nib_lut[HUFF_LUT_SIZE];
    build_huff_lut(shi_len, 256, shi_lut);
    build_huff_lut(hdr.nib_len, 256, nib_lut);

    uint8_t shi_dec[WAFER_BLKS + 4];
    size_t s_bp0 = 0, s_bp1 = 0, s_bp2 = 0, s_bp3 = 0;
    const uint8_t *sp0 = shi_p[0], *sp1 = shi_p[1], *sp2 = shi_p[2], *sp3 = shi_p[3];
    uint32_t full_q = WAFER_BLKS / 4;
    for (uint32_t i = 0; i < full_q; ++i) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, sp0 + (s_bp0 >> 3), 8);
        memcpy(&w1, sp1 + (s_bp1 >> 3), 8);
        memcpy(&w2, sp2 + (s_bp2 >> 3), 8);
        memcpy(&w3, sp3 + (s_bp3 >> 3), 8);
        uint16_t e0 = shi_lut[(w0 >> (s_bp0 & 7)) & HUFF_LUT_MASK];
        uint16_t e1 = shi_lut[(w1 >> (s_bp1 & 7)) & HUFF_LUT_MASK];
        uint16_t e2 = shi_lut[(w2 >> (s_bp2 & 7)) & HUFF_LUT_MASK];
        uint16_t e3 = shi_lut[(w3 >> (s_bp3 & 7)) & HUFF_LUT_MASK];
        shi_dec[i * 4 + 0] = (uint8_t)e0;
        shi_dec[i * 4 + 1] = (uint8_t)e1;
        shi_dec[i * 4 + 2] = (uint8_t)e2;
        shi_dec[i * 4 + 3] = (uint8_t)e3;
        s_bp0 += e0 >> 8; s_bp1 += e1 >> 8; s_bp2 += e2 >> 8; s_bp3 += e3 >> 8;
    }
    for (uint32_t r = 0; r < (WAFER_BLKS & 3u); ++r) {
        size_t *bp = (r == 0) ? &s_bp0 : (r == 1) ? &s_bp1 : &s_bp2;
        uint64_t w;
        memcpy(&w, shi_p[r] + (*bp >> 3), 8);
        uint16_t e = shi_lut[(w >> (*bp & 7)) & HUFF_LUT_MASK];
        shi_dec[full_q * 4 + r] = (uint8_t)e;
        *bp += e >> 8;
    }

    const uint8_t *np0 = nib_p[0], *np1 = nib_p[1], *np2 = nib_p[2], *np3 = nib_p[3];
    size_t bp0 = 0, bp1 = 0, bp2 = 0, bp3 = 0;

    for (uint32_t b = 0; b < WAFER_BLKS; ++b) {
        uint8_t *blk = raw_out + (size_t)b * Q4_BLK_BYTES;
        blk[0] = slo_ptr[b];
        blk[1] = shi_dec[b];
        uint64_t *blk_q = (uint64_t *)(blk + 2);

        for (int step = 0; step < 4; ++step) {
            uint64_t w0, w1, w2, w3;
            memcpy(&w0, np0 + (bp0 >> 3), 8);
            memcpy(&w1, np1 + (bp1 >> 3), 8);
            memcpy(&w2, np2 + (bp2 >> 3), 8);
            memcpy(&w3, np3 + (bp3 >> 3), 8);

            w0 >>= (bp0 & 7); w1 >>= (bp1 & 7); w2 >>= (bp2 & 7); w3 >>= (bp3 & 7);

            uint16_t e0a = nib_lut[w0 & HUFF_LUT_MASK];
            uint16_t e1a = nib_lut[w1 & HUFF_LUT_MASK];
            uint16_t e2a = nib_lut[w2 & HUFF_LUT_MASK];
            uint16_t e3a = nib_lut[w3 & HUFF_LUT_MASK];

            uint32_t l0a = e0a >> 8, l1a = e1a >> 8, l2a = e2a >> 8, l3a = e3a >> 8;

            uint16_t e0b = nib_lut[(w0 >> l0a) & HUFF_LUT_MASK];
            uint16_t e1b = nib_lut[(w1 >> l1a) & HUFF_LUT_MASK];
            uint16_t e2b = nib_lut[(w2 >> l2a) & HUFF_LUT_MASK];
            uint16_t e3b = nib_lut[(w3 >> l3a) & HUFF_LUT_MASK];

            bp0 += l0a + (e0b >> 8);
            bp1 += l1a + (e1b >> 8);
            bp2 += l2a + (e2b >> 8);
            bp3 += l3a + (e3b >> 8);

            blk_q[step] =
                ((uint64_t)(uint8_t)e0a)       | ((uint64_t)(uint8_t)e1a << 8)  |
                ((uint64_t)(uint8_t)e2a << 16) | ((uint64_t)(uint8_t)e3a << 24) |
                ((uint64_t)(uint8_t)e0b << 32) | ((uint64_t)(uint8_t)e1b << 40) |
                ((uint64_t)(uint8_t)e2b << 48) | ((uint64_t)(uint8_t)e3b << 56);
        }
    }
    memcpy(raw_out + WAFER_BLKS * Q4_BLK_BYTES, hdr.tail, WAFER_TAIL);
    return 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    const uint8_t *comp_all;
    const uint64_t *comp_offs;
    uint8_t *dec_all;
    uint32_t start_idx;
    uint32_t end_idx;
} DecWorkerArgs;

static void *dec_worker(void *arg) {
    DecWorkerArgs *a = (DecWorkerArgs *)arg;
    for (uint32_t i = a->start_idx; i < a->end_idx; ++i) {
        decompress_wafer_huff_bmi2(a->comp_all + a->comp_offs[i], a->dec_all + (size_t)i * WAFER_BYTES);
    }
    return NULL;
}

/* Cold O_DIRECT QD=16 streaming read of `total_bytes` in 256 KiB chunks */
static double bench_odirect_qd16(const char *path, uint8_t *dst_buf, size_t total_bytes) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        perror("open O_DIRECT");
        return -1.0;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);

    size_t n_chunks = (total_bytes + WAFER_BYTES - 1) / WAFER_BYTES;
    struct aiocb cbs[QD];
    int active[QD] = {0};

    double t0 = now_sec();
    size_t next_chunk = 0;
    size_t completed = 0;

    while (completed < n_chunks) {
        for (int s = 0; s < QD && next_chunk < n_chunks; ++s) {
            if (!active[s]) {
                memset(&cbs[s], 0, sizeof(struct aiocb));
                cbs[s].aio_fildes = fd;
                cbs[s].aio_offset = (off_t)(next_chunk * WAFER_BYTES);
                cbs[s].aio_buf    = dst_buf + next_chunk * WAFER_BYTES;
                cbs[s].aio_nbytes = WAFER_BYTES;
                if (aio_read(&cbs[s]) != 0) { perror("aio_read"); close(fd); return -1.0; }
                active[s] = 1;
                next_chunk++;
            }
        }
        /* Poll/suspend for any completion */
        const struct aiocb *list[QD];
        int n_wait = 0;
        for (int s = 0; s < QD; ++s) if (active[s]) list[n_wait++] = &cbs[s];
        if (n_wait > 0) {
            aio_suspend(list, n_wait, NULL);
            for (int s = 0; s < QD; ++s) {
                if (active[s]) {
                    int err = aio_error(&cbs[s]);
                    if (err == 0) {
                        aio_return(&cbs[s]);
                        active[s] = 0;
                        completed++;
                    } else if (err != EINPROGRESS) {
                        fprintf(stderr, "aio_error %d\n", err);
                        close(fd);
                        return -1.0;
                    }
                }
            }
        }
    }
    double t1 = now_sec();
    close(fd);
    return t1 - t0;
}

/* Pipelined Cold O_DIRECT QD=16 + 2-core decompression */
typedef struct {
    const uint8_t *comp_buf;
    const uint64_t *comp_offs;
    uint8_t *dec_buf;
    volatile uint64_t *bytes_ready;
    volatile int *io_done;
    uint32_t start_w;
    uint32_t step_w;
    uint32_t n_wafers;
} PipeDecArgs;

static void *pipe_dec_worker(void *arg) {
    PipeDecArgs *a = (PipeDecArgs *)arg;
    for (uint32_t i = a->start_w; i < a->n_wafers; i += a->step_w) {
        uint64_t need_end = a->comp_offs[i + 1];
        while (*a->bytes_ready < need_end && !(*a->io_done)) {
            sched_yield();
        }
        decompress_wafer_huff_bmi2(a->comp_buf + a->comp_offs[i], a->dec_buf + (size_t)i * WAFER_BYTES);
    }
    return NULL;
}

static double bench_odirect_comp_plus_dec(const char *comp_path, uint8_t *comp_buf, size_t comp_file_bytes,
                                          const uint64_t *comp_offs, uint8_t *dec_buf, uint32_t n_wafers) {
    int fd = open(comp_path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT comp"); return -1.0; }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);

    size_t n_chunks = (comp_file_bytes + WAFER_BYTES - 1) / WAFER_BYTES;
    struct aiocb cbs[QD];
    int active[QD] = {0};
    size_t chunk_idx[QD] = {0};
    uint8_t *chunk_done = calloc(n_chunks, 1);

    volatile uint64_t bytes_ready = 0;
    volatile int io_done = 0;

    PipeDecArgs w0 = {comp_buf, comp_offs, dec_buf, &bytes_ready, &io_done, 0, 2, n_wafers};
    PipeDecArgs w1 = {comp_buf, comp_offs, dec_buf, &bytes_ready, &io_done, 1, 2, n_wafers};
    pthread_t th0, th1;

    double t0 = now_sec();
    pthread_create(&th0, NULL, pipe_dec_worker, &w0);
    pthread_create(&th1, NULL, pipe_dec_worker, &w1);

    size_t next_chunk = 0;
    size_t completed = 0;
    size_t contiguous_chunk = 0;

    while (completed < n_chunks) {
        for (int s = 0; s < QD && next_chunk < n_chunks; ++s) {
            if (!active[s]) {
                memset(&cbs[s], 0, sizeof(struct aiocb));
                cbs[s].aio_fildes = fd;
                cbs[s].aio_offset = (off_t)(next_chunk * WAFER_BYTES);
                cbs[s].aio_buf    = comp_buf + next_chunk * WAFER_BYTES;
                cbs[s].aio_nbytes = WAFER_BYTES;
                if (aio_read(&cbs[s]) != 0) { perror("aio_read"); close(fd); return -1.0; }
                active[s] = 1;
                chunk_idx[s] = next_chunk;
                next_chunk++;
            }
        }
        const struct aiocb *list[QD];
        int n_wait = 0;
        for (int s = 0; s < QD; ++s) if (active[s]) list[n_wait++] = &cbs[s];
        if (n_wait > 0) {
            aio_suspend(list, n_wait, NULL);
            for (int s = 0; s < QD; ++s) {
                if (active[s] && aio_error(&cbs[s]) == 0) {
                    aio_return(&cbs[s]);
                    active[s] = 0;
                    chunk_done[chunk_idx[s]] = 1;
                    completed++;
                }
            }
            while (contiguous_chunk < n_chunks && chunk_done[contiguous_chunk]) {
                contiguous_chunk++;
            }
            bytes_ready = contiguous_chunk * WAFER_BYTES;
        }
    }
    io_done = 1;
    pthread_join(th0, NULL);
    pthread_join(th1, NULL);
    double t1 = now_sec();

    free(chunk_done);
    close(fd);
    return t1 - t0;
}

int main(void) {
    const char *asi_path  = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    const char *raw_path  = "/tmp/exp_t1_raw.bin";
    const char *comp_path = "/tmp/exp_t1_comp.bin";

    int fd = open(asi_path, O_RDONLY);
    if (fd < 0) { perror("open asi"); return 1; }

    AsiV2Header hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) || hdr.magic != ASI_V2_MAGIC) return 1;
    AsiV2SectionEntry *secs = calloc(hdr.n_sections, sizeof(AsiV2SectionEntry));
    if (pread(fd, secs, hdr.n_sections * sizeof(AsiV2SectionEntry), (off_t)hdr.section_table_offset) <= 0) return 1;
    uint64_t w_off = 0;
    for (uint32_t i = 0; i < hdr.n_sections; ++i) if (secs[i].type == ASI_SEC_WEIGHTS) { w_off = secs[i].offset; break; }
    free(secs);

    AsiV2WeightsHeader whdr;
    if (pread(fd, &whdr, sizeof(whdr), (off_t)w_off) != sizeof(whdr)) return 1;
    AsiV2TensorEntry *tensors = calloc(whdr.n_tensors, sizeof(AsiV2TensorEntry));
    if (pread(fd, tensors, whdr.n_tensors * sizeof(AsiV2TensorEntry), (off_t)(w_off + sizeof(whdr))) <= 0) return 1;
    uint64_t abs_data_base = w_off + whdr.data_offset;

    size_t raw_total = (size_t)NUM_WAFERS * WAFER_BYTES; /* 256 MiB */
    uint8_t *raw_all  = aligned_alloc(4096, raw_total);
    uint8_t *comp_all = aligned_alloc(4096, raw_total + WAFER_BYTES);
    uint8_t *dec_all  = aligned_alloc(4096, raw_total);
    uint64_t *comp_offs = calloc(NUM_WAFERS + 1, sizeof(uint64_t));

    /* Sample 1024 wafers (256 MiB) evenly across Q4_REPACK tensors */
    uint32_t collected = 0;
    uint64_t comp_cursor = 0;
    for (uint32_t t = 0; t < whdr.n_tensors && collected < NUM_WAFERS; ++t) {
        if (tensors[t].quant_type != ASI_QUANT_Q4_REPACK) continue;
        uint64_t n_w = tensors[t].data_size / WAFER_BYTES;
        if (n_w == 0) continue;
        uint64_t take = (n_w >= 4) ? 4 : n_w;
        uint64_t step = n_w / take;
        for (uint64_t k = 0; k < take && collected < NUM_WAFERS; ++k) {
            uint64_t blk_off = ((k * step * WAFER_BYTES) / Q4_BLK_BYTES) * Q4_BLK_BYTES;
            if (blk_off + WAFER_BYTES > tensors[t].data_size) break;
            uint8_t *dst = raw_all + (size_t)collected * WAFER_BYTES;
            if (pread(fd, dst, WAFER_BYTES, (off_t)(abs_data_base + tensors[t].data_offset + blk_off)) != (ssize_t)WAFER_BYTES)
                continue;
            comp_offs[collected] = comp_cursor;
            size_t csz = compress_wafer_huff(dst, comp_all + comp_cursor);
            comp_cursor += csz;
            collected++;
        }
    }
    comp_offs[collected] = comp_cursor;
    free(tensors);
    close(fd);

    size_t comp_file_bytes = ((comp_cursor + WAFER_BYTES - 1) / WAFER_BYTES) * WAFER_BYTES;
    memset(comp_all + comp_cursor, 0, comp_file_bytes - comp_cursor);

    printf("Packed %u wafers (256.00 MiB raw -> %.2f MiB comp, ratio=%.4fx)\n",
           collected, (double)comp_cursor / (1024.0 * 1024.0), (double)raw_total / (double)comp_cursor);

    /* Write /tmp/exp_t1_raw.bin and /tmp/exp_t1_comp.bin */
    int rfd = open(raw_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int cfd = open(comp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (rfd < 0 || cfd < 0) { perror("create tmp"); return 1; }
    for (size_t off = 0; off < raw_total; off += WAFER_BYTES) {
        if (write(rfd, raw_all + off, WAFER_BYTES) != (ssize_t)WAFER_BYTES) { perror("write raw"); return 1; }
    }
    for (size_t off = 0; off < comp_file_bytes; off += WAFER_BYTES) {
        if (write(cfd, comp_all + off, WAFER_BYTES) != (ssize_t)WAFER_BYTES) { perror("write comp"); return 1; }
    }
    fsync(rfd); fsync(cfd);
    close(rfd); close(cfd);

    /* 1. Pure CPU decompression (1-core & 2-core on 0,2), pre-faulted dst */
    memset(dec_all, 0, raw_total);
    double t0 = now_sec();
    for (uint32_t i = 0; i < collected; ++i) {
        decompress_wafer_huff_bmi2(comp_all + comp_offs[i], dec_all + (size_t)i * WAFER_BYTES);
    }
    double t_1c = now_sec() - t0;

    memset(dec_all, 0, raw_total);
    pthread_t th0, th1;
    DecWorkerArgs a0 = {comp_all, comp_offs, dec_all, 0, collected / 2};
    DecWorkerArgs a1 = {comp_all, comp_offs, dec_all, collected / 2, collected};
    t0 = now_sec();
    pthread_create(&th0, NULL, dec_worker, &a0);
    pthread_create(&th1, NULL, dec_worker, &a1);
    pthread_join(th0, NULL);
    pthread_join(th1, NULL);
    double t_2c = now_sec() - t0;

    int exact_ok = (memcmp(raw_all, dec_all, raw_total) == 0);
    printf("Pure CPU Decompress (1-core)  : %.3f GiB/s (%.1f MB/s)\n",
           ((double)raw_total / (1024.0*1024.0*1024.0)) / t_1c, ((double)raw_total / 1e6) / t_1c);
    printf("Pure CPU Decompress (2-core)  : %.3f GiB/s (%.1f MB/s) [memcmp==0: %s]\n",
           ((double)raw_total / (1024.0*1024.0*1024.0)) / t_2c, ((double)raw_total / 1e6) / t_2c,
           exact_ok ? "PASS" : "FAIL");

    /* 2. Cold O_DIRECT Raw QD=16 */
    memset(dec_all, 0, raw_total);
    double t_od_raw = bench_odirect_qd16(raw_path, dec_all, raw_total);
    printf("Cold O_DIRECT Raw (QD=16)     : %.3f s -> %.1f MB/s (%.2f MiB/s)\n",
           t_od_raw, ((double)raw_total / 1e6) / t_od_raw, ((double)raw_total / (1024.0*1024.0)) / t_od_raw);

    /* 3. Cold O_DIRECT Comp I/O only QD=16 */
    memset(comp_all, 0, comp_file_bytes);
    double t_od_comp_io = bench_odirect_qd16(comp_path, comp_all, comp_file_bytes);
    printf("Cold O_DIRECT Comp IO (QD=16) : %.3f s -> %.1f MB/s wire (%.1f MB/s eff)\n",
           t_od_comp_io, ((double)comp_file_bytes / 1e6) / t_od_comp_io, ((double)raw_total / 1e6) / t_od_comp_io);

    /* 4. Cold O_DIRECT Comp + 2-core Decompress (Pipelined) */
    memset(comp_all, 0, comp_file_bytes);
    memset(dec_all, 0, raw_total);
    double t_od_pipe = bench_odirect_comp_plus_dec(comp_path, comp_all, comp_file_bytes, comp_offs, dec_all, collected);
    int pipe_ok = (memcmp(raw_all, dec_all, raw_total) == 0);
    printf("Cold O_DIRECT Comp+Dec (QD=16): %.3f s -> %.1f MB/s eff Q4_REPACK (%.2f MiB/s) [memcmp==0: %s]\n",
           t_od_pipe, ((double)raw_total / 1e6) / t_od_pipe, ((double)raw_total / (1024.0*1024.0)) / t_od_pipe,
           pipe_ok ? "PASS" : "FAIL");

    unlink(raw_path);
    unlink(comp_path);
    free(raw_all);
    free(comp_all);
    free(dec_all);
    free(comp_offs);
    return (exact_ok && pipe_ok) ? 0 : 2;
}
