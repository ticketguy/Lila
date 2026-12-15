#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>

#define ASI_V2_MAGIC 0x41534921u
#define ASI_SEC_WEIGHTS 0x02u
#define ASI_QUANT_Q4_REPACK 100u
#define Q4_BLK_BYTES 34u
#define WAFER_BYTES (256u * 1024u)
#define WAFER_BLKS  (WAFER_BYTES / Q4_BLK_BYTES) /* 7710 blocks = 262140 B */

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

static double shannon_entropy(const uint64_t *counts, size_t n_syms, uint64_t total) {
    if (total == 0) return 0.0;
    double h = 0.0;
    double inv = 1.0 / (double)total;
    for (size_t i = 0; i < n_syms; ++i) {
        if (counts[i] > 0) {
            double p = (double)counts[i] * inv;
            h -= p * log2(p);
        }
    }
    return h;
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

int main(int argc, char **argv) {
    const char *asi_path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    const char *dump_path = NULL;
    if (argc >= 2) asi_path = argv[1];
    if (argc >= 3) dump_path = argv[2];

    int fd = open(asi_path, O_RDONLY);
    if (fd < 0) {
        perror("open asi");
        return 1;
    }

    AsiV2Header hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) || hdr.magic != ASI_V2_MAGIC) {
        fprintf(stderr, "Invalid ASI header\n");
        return 1;
    }

    AsiV2SectionEntry *secs = calloc(hdr.n_sections, sizeof(AsiV2SectionEntry));
    if (pread(fd, secs, hdr.n_sections * sizeof(AsiV2SectionEntry), (off_t)hdr.section_table_offset) <= 0) {
        perror("pread sections");
        return 1;
    }

    uint64_t w_off = 0;
    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        if (secs[i].type == ASI_SEC_WEIGHTS) {
            w_off = secs[i].offset;
            break;
        }
    }
    free(secs);

    AsiV2WeightsHeader whdr;
    if (pread(fd, &whdr, sizeof(whdr), (off_t)w_off) != sizeof(whdr)) {
        perror("pread weights hdr");
        return 1;
    }

    AsiV2TensorEntry *tensors = calloc(whdr.n_tensors, sizeof(AsiV2TensorEntry));
    if (pread(fd, tensors, whdr.n_tensors * sizeof(AsiV2TensorEntry), (off_t)(w_off + sizeof(whdr))) <= 0) {
        perror("pread tensor table");
        return 1;
    }

    uint64_t abs_data_base = w_off + whdr.data_offset;

    uint64_t nibble_hist[16] = {0};
    uint64_t scale_lo_hist[256] = {0};
    uint64_t scale_hi_hist[256] = {0};
    uint64_t scale_byte_hist[256] = {0};
    uint64_t bitplane_ones[4] = {0};
    uint64_t total_blocks = 0;
    uint64_t total_wafers = 0;

    uint8_t *wafer_buf = aligned_alloc(4096, WAFER_BYTES);
    FILE *dump_fp = dump_path ? fopen(dump_path, "wb") : NULL;

    /* Sample up to 16 wafers per target tensor across layers 0,15,31,47,63 (>= 256 wafers total) */
    for (uint32_t t = 0; t < whdr.n_tensors; ++t) {
        if (tensors[t].quant_type != ASI_QUANT_Q4_REPACK) continue;
        if (!is_target_tensor(tensors[t].name)) continue;

        uint64_t n_wafers_in_tensor = tensors[t].data_size / WAFER_BYTES;
        if (n_wafers_in_tensor == 0) continue;

        uint64_t step = n_wafers_in_tensor / 12;
        if (step == 0) step = 1;

        uint64_t sampled_here = 0;
        for (uint64_t w = 0; w < n_wafers_in_tensor && sampled_here < 12; w += step) {
            /* Align read start to a 34-byte block boundary inside the tensor */
            uint64_t raw_off = w * WAFER_BYTES;
            uint64_t blk_off = (raw_off / Q4_BLK_BYTES) * Q4_BLK_BYTES;
            if (blk_off + WAFER_BYTES > tensors[t].data_size) break;

            ssize_t r = pread(fd, wafer_buf, WAFER_BYTES, (off_t)(abs_data_base + tensors[t].data_offset + blk_off));
            if (r != (ssize_t)WAFER_BYTES) continue;

            if (dump_fp) {
                fwrite(wafer_buf, 1, WAFER_BYTES, dump_fp);
            }

            for (uint32_t b = 0; b < WAFER_BLKS; ++b) {
                const uint8_t *blk = wafer_buf + (size_t)b * Q4_BLK_BYTES;
                uint8_t s0 = blk[0];
                uint8_t s1 = blk[1];
                scale_lo_hist[s0]++;
                scale_hi_hist[s1]++;
                scale_byte_hist[s0]++;
                scale_byte_hist[s1]++;

                for (int i = 2; i < 34; ++i) {
                    uint8_t byte = blk[i];
                    uint8_t n0 = byte & 0x0Fu;
                    uint8_t n1 = (byte >> 4) & 0x0Fu;
                    nibble_hist[n0]++;
                    nibble_hist[n1]++;
                    for (int p = 0; p < 4; ++p) {
                        bitplane_ones[p] += ((n0 >> p) & 1u) + ((n1 >> p) & 1u);
                    }
                }
            }
            total_blocks += WAFER_BLKS;
            total_wafers++;
            sampled_here++;
        }
    }

    if (dump_fp) fclose(dump_fp);
    free(wafer_buf);
    free(tensors);
    close(fd);

    uint64_t total_nibbles = total_blocks * 64ULL;
    uint64_t total_scale_bytes = total_blocks * 2ULL;
    uint64_t total_raw_bytes = total_blocks * 34ULL;

    double h_nibble = shannon_entropy(nibble_hist, 16, total_nibbles);
    double h_scale_byte = shannon_entropy(scale_byte_hist, 256, total_scale_bytes);
    double h_scale_lo = shannon_entropy(scale_lo_hist, 256, total_blocks);
    double h_scale_hi = shannon_entropy(scale_hi_hist, 256, total_blocks);

    double h_planes[4];
    double h_planes_sum = 0.0;
    for (int p = 0; p < 4; ++p) {
        uint64_t c[2] = { total_nibbles - bitplane_ones[p], bitplane_ones[p] };
        h_planes[p] = shannon_entropy(c, 2, total_nibbles);
        h_planes_sum += h_planes[p];
    }

    double theo_bits_per_blk = 64.0 * h_nibble + (h_scale_lo + h_scale_hi);
    double theo_ratio = (34.0 * 8.0) / theo_bits_per_blk;
    double theo_nibble_only_ratio = (34.0 * 8.0) / (64.0 * h_nibble + 16.0);

    printf("=== T1 Entropy Audit (Qwen3.5-27B Q4_REPACK) ===\n");
    printf("Sampled wafers      : %llu (256 KiB each, %.2f MiB)\n",
           (unsigned long long)total_wafers, (double)(total_wafers * WAFER_BYTES) / (1024.0 * 1024.0));
    printf("Total 34B blocks    : %llu (%llu raw bytes)\n",
           (unsigned long long)total_blocks, (unsigned long long)total_raw_bytes);
    printf("Nibble entropy      : %.5f bits/nibble (raw = 4.00000)\n", h_nibble);
    printf("Scale byte entropy  : %.5f bits/byte (lo=%.5f, hi=%.5f)\n",
           h_scale_byte, h_scale_lo, h_scale_hi);
    printf("Bit-plane entropies : b0=%.5f b1=%.5f b2=%.5f b3(sign)=%.5f (sum=%.5f)\n",
           h_planes[0], h_planes[1], h_planes[2], h_planes[3], h_planes_sum);
    printf("Theoretical ratio   : %.4fx (%.2f%% size) [with scale coding]\n",
           theo_ratio, 100.0 / theo_ratio);
    printf("Theoretical ratio   : %.4fx (%.2f%% size) [nibble-only, raw 2B scale]\n",
           theo_nibble_only_ratio, 100.0 / theo_nibble_only_ratio);
    printf("\nNibble Histogram (q = nibble - 8, 0..15):\n");
    for (int i = 0; i < 16; ++i) {
        double pct = 100.0 * (double)nibble_hist[i] / (double)total_nibbles;
        printf("  nib[%2d] (q=%+2d): %12llu (%6.3f%%)\n",
               i, i - 8, (unsigned long long)nibble_hist[i], pct);
    }

    return 0;
}
