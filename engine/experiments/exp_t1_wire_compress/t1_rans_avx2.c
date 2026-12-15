#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>

#define ASI_V2_MAGIC        0x41534921u
#define ASI_SEC_WEIGHTS     0x02u
#define ASI_QUANT_Q4_REPACK 100u

#define Q4_BLK_BYTES 34u
#define WAFER_BYTES  (256u * 1024u)
#define WAFER_BLKS   (WAFER_BYTES / Q4_BLK_BYTES) /* 7710 */
#define WAFER_TAIL   (WAFER_BYTES % Q4_BLK_BYTES) /* 4 */

/* Canonical Huffman parameters: MAX_BITS = 11 -> 2048-entry LUT (4 KiB, L1D resident) */
#define HUFF_MAX_BITS 11u
#define HUFF_LUT_SIZE (1u << HUFF_MAX_BITS) /* 2048 */
#define HUFF_LUT_MASK (HUFF_LUT_SIZE - 1u)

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
    uint32_t magic;       /* 'T1H1' */
    uint32_t raw_bytes;   /* 262144 */
    uint32_t comp_bytes;  /* total compressed wafer size */
    uint8_t  tail[4];     /* trailing 4 bytes */
    uint32_t nib_stream_bytes[4];
    uint32_t shi_stream_bytes[4];
    uint16_t shi_n_syms;
    uint16_t pad;
    uint8_t  nib_len[256]; /* bit length (0..11) for each 2-nibble byte */
} __attribute__((packed)) WaferHuffHeader;

/* Build length-limited (<= HUFF_MAX_BITS) Huffman code lengths from counts */
static void build_limited_huff_lengths(const uint32_t *counts, int n_syms, uint8_t *lens) {
    memset(lens, 0, (size_t)n_syms);

    /* Collect active symbols */
    int active[256];
    int n_act = 0;
    for (int i = 0; i < n_syms; ++i) {
        if (counts[i] > 0) active[n_act++] = i;
    }
    if (n_act == 0) return;
    if (n_act == 1) {
        lens[active[0]] = 1;
        return;
    }

    /* Simple binary Huffman tree via O(N^2) min-two selection (N <= 256) */
    uint64_t weight[512];
    int parent[512];
    int used[512];
    int n_nodes = n_act;
    for (int i = 0; i < n_act; ++i) {
        weight[i] = counts[active[i]];
        parent[i] = -1;
        used[i] = 0;
    }

    for (int step = 0; step < n_act - 1; ++step) {
        int m1 = -1, m2 = -1;
        for (int i = 0; i < n_nodes; ++i) {
            if (used[i]) continue;
            if (m1 < 0 || weight[i] < weight[m1]) {
                m2 = m1;
                m1 = i;
            } else if (m2 < 0 || weight[i] < weight[m2]) {
                m2 = i;
            }
        }
        used[m1] = 1;
        used[m2] = 1;
        weight[n_nodes] = weight[m1] + weight[m2];
        parent[n_nodes] = -1;
        used[n_nodes] = 0;
        parent[m1] = n_nodes;
        parent[m2] = n_nodes;
        n_nodes++;
    }

    int overflow = 0;
    for (int i = 0; i < n_act; ++i) {
        int d = 0;
        int cur = i;
        while (parent[cur] >= 0) {
            d++;
            cur = parent[cur];
        }
        if (d > (int)HUFF_MAX_BITS) {
            d = (int)HUFF_MAX_BITS;
            overflow = 1;
        }
        lens[active[i]] = (uint8_t)d;
    }

    if (overflow) {
        /* Fix Kraft sum to <= HUFF_LUT_SIZE (2048) */
        uint32_t kraft = 0;
        for (int i = 0; i < n_act; ++i) {
            kraft += 1u << (HUFF_MAX_BITS - lens[active[i]]);
        }
        /* Sort active by count descending (or length ascending) and lengthen shortest codes */
        while (kraft > HUFF_LUT_SIZE) {
            for (int l = (int)HUFF_MAX_BITS - 1; l >= 1 && kraft > HUFF_LUT_SIZE; --l) {
                for (int i = 0; i < n_act && kraft > HUFF_LUT_SIZE; ++i) {
                    int s = active[i];
                    if (lens[s] == l) {
                        uint32_t drop = 1u << (HUFF_MAX_BITS - l - 1);
                        lens[s]++;
                        kraft -= drop;
                    }
                }
            }
        }
        /* Reclaim any unused Kraft slack so codes are valid prefix-free */
        while (kraft < HUFF_LUT_SIZE) {
            int improved = 0;
            for (int l = 2; l <= (int)HUFF_MAX_BITS && kraft < HUFF_LUT_SIZE; ++l) {
                for (int i = 0; i < n_act && kraft < HUFF_LUT_SIZE; ++i) {
                    int s = active[i];
                    if (lens[s] == l) {
                        uint32_t add = 1u << (HUFF_MAX_BITS - l);
                        if (kraft + add <= HUFF_LUT_SIZE) {
                            lens[s]--;
                            kraft += add;
                            improved = 1;
                        }
                    }
                }
            }
            if (!improved) break;
        }
    }
}

/* Canonical Huffman code assignment (LSB-first bit-order for zero-reverse BMI2 decoding) */
static void build_canonical_codes(const uint8_t *lens, int n_syms, uint16_t *codes) {
    uint16_t bl_count[HUFF_MAX_BITS + 1] = {0};
    for (int i = 0; i < n_syms; ++i) {
        if (lens[i] > 0) bl_count[lens[i]]++;
    }
    uint16_t next_code[HUFF_MAX_BITS + 1] = {0};
    uint16_t code = 0;
    for (uint32_t bits = 1; bits <= HUFF_MAX_BITS; ++bits) {
        code = (uint16_t)((code + bl_count[bits - 1]) << 1);
        next_code[bits] = code;
    }
    for (int i = 0; i < n_syms; ++i) {
        uint8_t l = lens[i];
        if (l > 0) {
            uint16_t msb_code = next_code[l]++;
            /* Bit-reverse l bits so it sits at LSBs of bit-stream */
            uint16_t rev = 0;
            for (uint8_t b = 0; b < l; ++b) {
                rev |= (uint16_t)(((msb_code >> (l - 1 - b)) & 1u) << b);
            }
            codes[i] = rev;
        } else {
            codes[i] = 0;
        }
    }
}

/* Build 2048-entry L1-resident decoder LUT: entry = sym | (len << 8) */
static void build_huff_lut(const uint8_t *lens, int n_syms, uint16_t *lut) {
    uint16_t codes[256];
    build_canonical_codes(lens, n_syms, codes);

    for (int s = 0; s < n_syms; ++s) {
        uint8_t l = lens[s];
        if (l == 0) continue;
        uint16_t val = (uint16_t)((uint16_t)s | ((uint16_t)l << 8));
        uint16_t c = codes[s];
        uint32_t step = 1u << l;
        for (uint32_t idx = c; idx < HUFF_LUT_SIZE; idx += step) {
            lut[idx] = val;
        }
    }
}

static size_t compress_wafer_huff(const uint8_t *raw, uint8_t *comp_out) {
    uint8_t slo[WAFER_BLKS];
    uint8_t shi[WAFER_BLKS];
    uint8_t nib_bytes[WAFER_BLKS * 32]; /* 246,720 bytes */

    uint32_t shi_cnt[256] = {0};
    uint32_t nib_cnt[256] = {0};

    for (uint32_t b = 0; b < WAFER_BLKS; ++b) {
        const uint8_t *blk = raw + (size_t)b * Q4_BLK_BYTES;
        slo[b] = blk[0];
        uint8_t h = blk[1];
        shi[b] = h;
        shi_cnt[h]++;
        uint8_t *dst = nib_bytes + (size_t)b * 32;
        memcpy(dst, blk + 2, 32);
        for (int i = 0; i < 32; ++i) {
            nib_cnt[dst[i]]++;
        }
    }

    WaferHuffHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = 0x31483154u; /* 'T1H1' */
    hdr.raw_bytes = WAFER_BYTES;
    memcpy(hdr.tail, raw + WAFER_BLKS * Q4_BLK_BYTES, WAFER_TAIL);

    uint8_t shi_len[256];
    build_limited_huff_lengths(shi_cnt, 256, shi_len);
    build_limited_huff_lengths(nib_cnt, 256, hdr.nib_len);

    uint16_t shi_codes[256], nib_codes[256];
    build_canonical_codes(shi_len, 256, shi_codes);
    build_canonical_codes(hdr.nib_len, 256, nib_codes);

    uint16_t shi_nz = 0;
    for (int i = 0; i < 256; ++i) {
        if (shi_len[i] > 0) shi_nz++;
    }
    hdr.shi_n_syms = shi_nz;

    uint8_t *wp = comp_out + sizeof(WaferHuffHeader);
    for (int i = 0; i < 256; ++i) {
        if (shi_len[i] > 0) {
            *wp++ = (uint8_t)i;
            *wp++ = shi_len[i];
        }
    }

    memcpy(wp, slo, WAFER_BLKS);
    wp += WAFER_BLKS;

    /* Encode 4-stream scale_hi */
    uint8_t shi_tmp[4][4096];
    for (int k = 0; k < 4; ++k) {
        uint64_t bitbuf = 0;
        int bitpos = 0;
        size_t bytepos = 0;
        for (uint32_t idx = (uint32_t)k; idx < WAFER_BLKS; idx += 4) {
            uint8_t s = shi[idx];
            uint8_t l = shi_len[s];
            bitbuf |= ((uint64_t)shi_codes[s]) << bitpos;
            bitpos += l;
            while (bitpos >= 8) {
                shi_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bitpos -= 8;
            }
        }
        if (bitpos > 0) {
            shi_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu);
        }
        /* Pad 8 bytes at end for safe unaligned uint64_t loads in decoder */
        memset(shi_tmp[k] + bytepos, 0, 8);
        uint32_t out_b = (uint32_t)(bytepos + 8);
        hdr.shi_stream_bytes[k] = out_b;
        memcpy(wp, shi_tmp[k], out_b);
        wp += out_b;
    }

    /* Encode 4-stream nib_bytes (246,720 bytes = 7710 * 32 -> 61,680 per stream, even!) */
    static uint8_t nib_tmp[4][75000];
    for (int k = 0; k < 4; ++k) {
        uint64_t bitbuf = 0;
        int bitpos = 0;
        size_t bytepos = 0;
        for (uint32_t idx = (uint32_t)k; idx < WAFER_BLKS * 32u; idx += 4) {
            uint8_t s = nib_bytes[idx];
            uint8_t l = hdr.nib_len[s];
            bitbuf |= ((uint64_t)nib_codes[s]) << bitpos;
            bitpos += l;
            while (bitpos >= 8) {
                nib_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu);
                bitbuf >>= 8;
                bitpos -= 8;
            }
        }
        if (bitpos > 0) {
            nib_tmp[k][bytepos++] = (uint8_t)(bitbuf & 0xFFu);
        }
        memset(nib_tmp[k] + bytepos, 0, 8);
        uint32_t out_b = (uint32_t)(bytepos + 8);
        hdr.nib_stream_bytes[k] = out_b;
        memcpy(wp, nib_tmp[k], out_b);
        wp += out_b;
    }

    hdr.comp_bytes = (uint32_t)(wp - comp_out);
    memcpy(comp_out, &hdr, sizeof(WaferHuffHeader));
    return hdr.comp_bytes;
}

/* Branchless 8-stream BMI2 Canonical Huffman Decompressor + Direct 34B Block Assembly */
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
    for (int k = 0; k < 4; ++k) {
        shi_p[k] = rp;
        rp += hdr.shi_stream_bytes[k];
    }

    const uint8_t *nib_p[4];
    for (int k = 0; k < 4; ++k) {
        nib_p[k] = rp;
        rp += hdr.nib_stream_bytes[k];
    }

    uint16_t shi_lut[HUFF_LUT_SIZE];
    uint16_t nib_lut[HUFF_LUT_SIZE];
    build_huff_lut(shi_len, 256, shi_lut);
    build_huff_lut(hdr.nib_len, 256, nib_lut);

    /* Decode scale_hi (7710 bytes, 4-stream branchless) */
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
        s_bp0 += e0 >> 8;
        s_bp1 += e1 >> 8;
        s_bp2 += e2 >> 8;
        s_bp3 += e3 >> 8;
    }
    for (uint32_t r = 0; r < (WAFER_BLKS & 3u); ++r) {
        size_t *bp = (r == 0) ? &s_bp0 : (r == 1) ? &s_bp1 : &s_bp2;
        uint64_t w;
        memcpy(&w, shi_p[r] + (*bp >> 3), 8);
        uint16_t e = shi_lut[(w >> (*bp & 7)) & HUFF_LUT_MASK];
        shi_dec[full_q * 4 + r] = (uint8_t)e;
        *bp += e >> 8;
    }

    /* Decode 4-stream nib_bytes, 2 symbols per stream load (zero register spills) */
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

            w0 >>= (bp0 & 7);
            w1 >>= (bp1 & 7);
            w2 >>= (bp2 & 7);
            w3 >>= (bp3 & 7);

            uint16_t e0a = nib_lut[w0 & HUFF_LUT_MASK];
            uint16_t e1a = nib_lut[w1 & HUFF_LUT_MASK];
            uint16_t e2a = nib_lut[w2 & HUFF_LUT_MASK];
            uint16_t e3a = nib_lut[w3 & HUFF_LUT_MASK];

            uint32_t l0a = e0a >> 8;
            uint32_t l1a = e1a >> 8;
            uint32_t l2a = e2a >> 8;
            uint32_t l3a = e3a >> 8;

            uint16_t e0b = nib_lut[(w0 >> l0a) & HUFF_LUT_MASK];
            uint16_t e1b = nib_lut[(w1 >> l1a) & HUFF_LUT_MASK];
            uint16_t e2b = nib_lut[(w2 >> l2a) & HUFF_LUT_MASK];
            uint16_t e3b = nib_lut[(w3 >> l3a) & HUFF_LUT_MASK];

            bp0 += l0a + (e0b >> 8);
            bp1 += l1a + (e1b >> 8);
            bp2 += l2a + (e2b >> 8);
            bp3 += l3a + (e3b >> 8);

            uint64_t out64 =
                ((uint64_t)(uint8_t)e0a)       | ((uint64_t)(uint8_t)e1a << 8)  |
                ((uint64_t)(uint8_t)e2a << 16) | ((uint64_t)(uint8_t)e3a << 24) |
                ((uint64_t)(uint8_t)e0b << 32) | ((uint64_t)(uint8_t)e1b << 40) |
                ((uint64_t)(uint8_t)e2b << 48) | ((uint64_t)(uint8_t)e3b << 56);
            blk_q[step] = out64;
        }
    }

    memcpy(raw_out + WAFER_BLKS * Q4_BLK_BYTES, hdr.tail, WAFER_TAIL);
    return 0;
}

static int is_target_tensor(const char *name) {
    const char *layers[] = {"blk.0.", "blk.15.", "blk.31.", "blk.47.", "blk.63."};
    int match_layer = 0;
    for (int i = 0; i < 5; ++i) {
        if (strncmp(name, layers[i], strlen(layers[i])) == 0) {
            match_layer = 1;
            break;
        }
    }
    if (!match_layer) return 0;
    if (strstr(name, "attn_qkv") || strstr(name, "attn_gate") ||
        strstr(name, "attn_q.") || strstr(name, "attn_output") ||
        strstr(name, "ffn_gate") || strstr(name, "ffn_up") ||
        strstr(name, "ffn_down")) {
        return 1;
    }
    return 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *asi_path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    if (argc >= 2) asi_path = argv[1];

    int fd = open(asi_path, O_RDONLY);
    if (fd < 0) { perror("open asi"); return 1; }

    AsiV2Header hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) || hdr.magic != ASI_V2_MAGIC) return 1;

    AsiV2SectionEntry *secs = calloc(hdr.n_sections, sizeof(AsiV2SectionEntry));
    if (pread(fd, secs, hdr.n_sections * sizeof(AsiV2SectionEntry), (off_t)hdr.section_table_offset) <= 0) return 1;

    uint64_t w_off = 0;
    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        if (secs[i].type == ASI_SEC_WEIGHTS) { w_off = secs[i].offset; break; }
    }
    free(secs);

    AsiV2WeightsHeader whdr;
    if (pread(fd, &whdr, sizeof(whdr), (off_t)w_off) != sizeof(whdr)) return 1;

    AsiV2TensorEntry *tensors = calloc(whdr.n_tensors, sizeof(AsiV2TensorEntry));
    if (pread(fd, tensors, whdr.n_tensors * sizeof(AsiV2TensorEntry), (off_t)(w_off + sizeof(whdr))) <= 0) return 1;

    uint64_t abs_data_base = w_off + whdr.data_offset;

    uint8_t *raw_buf  = aligned_alloc(4096, WAFER_BYTES);
    uint8_t *comp_buf = aligned_alloc(4096, WAFER_BYTES + 65536);
    uint8_t *dec_buf  = aligned_alloc(4096, WAFER_BYTES);

    uint64_t total_wafers = 0;
    uint64_t total_raw_bytes = 0;
    uint64_t total_comp_bytes = 0;
    uint64_t bit_exact_pass = 0;
    double   total_dec_sec = 0.0;

    for (uint32_t t = 0; t < whdr.n_tensors; ++t) {
        if (tensors[t].quant_type != ASI_QUANT_Q4_REPACK) continue;
        if (!is_target_tensor(tensors[t].name)) continue;

        uint64_t n_wafers = tensors[t].data_size / WAFER_BYTES;
        if (n_wafers == 0) continue;
        uint64_t step = n_wafers / 12;
        if (step == 0) step = 1;

        uint64_t sampled_here = 0;
        for (uint64_t w = 0; w < n_wafers && sampled_here < 12; w += step) {
            uint64_t raw_off = w * WAFER_BYTES;
            uint64_t blk_off = (raw_off / Q4_BLK_BYTES) * Q4_BLK_BYTES;
            if (blk_off + WAFER_BYTES > tensors[t].data_size) break;

            if (pread(fd, raw_buf, WAFER_BYTES, (off_t)(abs_data_base + tensors[t].data_offset + blk_off)) != (ssize_t)WAFER_BYTES)
                continue;

            size_t csz = compress_wafer_huff(raw_buf, comp_buf);

            double t0 = now_sec();
            int rc = decompress_wafer_huff_bmi2(comp_buf, dec_buf);
            double t1 = now_sec();
            total_dec_sec += (t1 - t0);

            if (rc == 0 && memcmp(raw_buf, dec_buf, WAFER_BYTES) == 0) {
                bit_exact_pass++;
            } else {
                fprintf(stderr, "FAIL bit-exact on %s wafer %llu!\n", tensors[t].name, (unsigned long long)w);
                return 2;
            }

            total_wafers++;
            total_raw_bytes += WAFER_BYTES;
            total_comp_bytes += csz;
            sampled_here++;
        }
    }

    double ratio = (double)total_raw_bytes / (double)total_comp_bytes;
    double gbps  = ((double)total_raw_bytes / (1024.0 * 1024.0 * 1024.0)) / total_dec_sec;

    printf("=== T1 8-Stream BMI2 Canonical Huffman Codec Verification ===\n");
    printf("Wafers tested   : %llu (bit-exact memcmp==0: %llu/%llu)\n",
           (unsigned long long)total_wafers,
           (unsigned long long)bit_exact_pass,
           (unsigned long long)total_wafers);
    printf("Total raw bytes : %llu (%.2f MiB)\n",
           (unsigned long long)total_raw_bytes, (double)total_raw_bytes / (1024.0 * 1024.0));
    printf("Total comp bytes: %llu (%.2f MiB)\n",
           (unsigned long long)total_comp_bytes, (double)total_comp_bytes / (1024.0 * 1024.0));
    printf("Real ratio      : %.4fx (%.2f%% of raw, %.2f%% savings)\n",
           ratio, 100.0 / ratio, 100.0 * (1.0 - 1.0 / ratio));
    printf("1-core dec speed: %.3f GiB/s (%.1f MB/s)\n",
           gbps, ((double)total_raw_bytes / 1e6) / total_dec_sec);

    free(raw_buf);
    free(comp_buf);
    free(dec_buf);
    free(tensors);
    close(fd);
    return 0;
}
