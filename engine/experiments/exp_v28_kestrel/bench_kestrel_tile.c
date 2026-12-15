#define _GNU_SOURCE
#include "kestrel_tile_stream.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void fill_deterministic_q4_0x2(uint8_t *buf, size_t n_bytes) {
    uint32_t s = 0x13579BDFu;
    for (size_t i = 0; i < n_bytes; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(s >> 24);
    }
    /* Set clean FP16 scales (0x3400 ~ 0.25) on every 36-byte block */
    for (size_t off = 0; off + 36u <= n_bytes; off += 36u) {
        buf[off + 0] = 0x00; buf[off + 1] = 0x34;
        buf[off + 2] = 0x00; buf[off + 3] = 0x34;
    }
}

int main(int argc, char **argv) {
    const char *test_file = (argc >= 2) ? argv[1]
        : "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_v28_kestrel/tmp_kestrel_256m.bin";
    int n_rounds = (argc >= 3) ? atoi(argv[2]) : 5;

    /* 1. Gate K1: Exactness on a 16 MiB matrix (rows=2048, cols=14336 -> 224*36=8064 B/row) */
    const int k1_rows = 2048;
    const int cols = 14336;
    const int n_blk = cols / 64;
    const size_t row_bytes = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
    const size_t k1_bytes = (size_t)k1_rows * row_bytes;

    float *x_f32 = (float *)malloc((size_t)cols * sizeof(float));
    for (int i = 0; i < cols; ++i) x_f32[i] = sinf((float)i * 0.013f) * 0.5f;
    LilaQ8_32x2Block *qx = lila_q8_32x2_alloc((size_t)n_blk);
    quantize_vec_q8_32x2(qx, x_f32, cols);

    uint8_t *k1_mat = (uint8_t *)malloc(k1_bytes);
    fill_deterministic_q4_0x2(k1_mat, k1_bytes);

    int fd_k1 = open("/tmp/kestrel_k1.bin", O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd_k1 < 0) { perror("open k1 write"); return 1; }
    /* Write with 768-byte unaligned offset prefix to test unaligned O_DIRECT span logic too */
    uint8_t hdr_pad[768];
    memset(hdr_pad, 0xAA, sizeof(hdr_pad));
    if (write(fd_k1, hdr_pad, sizeof(hdr_pad)) != sizeof(hdr_pad)) return 1;
    size_t wdone = 0;
    while (wdone < k1_bytes) {
        ssize_t w = write(fd_k1, k1_mat + wdone, k1_bytes - wdone);
        if (w <= 0) return 1;
        wdone += (size_t)w;
    }
    close(fd_k1);

    float *out_ref = (float *)calloc((size_t)k1_rows, sizeof(float));
    float *out_k1  = (float *)calloc((size_t)k1_rows, sizeof(float));
    q4_0x2_matvec_range(out_ref, k1_mat, qx, 0, k1_rows, n_blk);

    int fd_k1_od = open("/tmp/kestrel_k1.bin", O_RDONLY | O_DIRECT);
    if (fd_k1_od < 0) {
        /* Fallback if /tmp is tmpfs: place k1 next to test_file */
        unlink("/tmp/kestrel_k1.bin");
        char k1_ext4[1024];
        snprintf(k1_ext4, sizeof(k1_ext4), "%s.k1", test_file);
        fd_k1 = open(k1_ext4, O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd_k1 < 0) { perror("open k1 ext4"); return 1; }
        if (write(fd_k1, hdr_pad, sizeof(hdr_pad)) != sizeof(hdr_pad)) return 1;
        wdone = 0;
        while (wdone < k1_bytes) {
            ssize_t w = write(fd_k1, k1_mat + wdone, k1_bytes - wdone);
            if (w <= 0) return 1;
            wdone += (size_t)w;
        }
        close(fd_k1);
        fd_k1_od = open(k1_ext4, O_RDONLY | O_DIRECT);
        unlink(k1_ext4);
    } else {
        unlink("/tmp/kestrel_k1.bin");
    }
    if (fd_k1_od < 0) { perror("open k1 O_DIRECT"); return 1; }

    KestrelTileStreamer *ks1 = kestrel_streamer_create(512u * 1024u, 2);
    KestrelStats st1;
    if (kestrel_stream_matvec_q4_0x2(ks1, fd_k1_od, sizeof(hdr_pad), k1_rows, cols, qx, out_k1, &st1) != 0) {
        fprintf(stderr, "K1 stream failed\n"); return 1;
    }
    double max_diff = 0.0;
    for (int i = 0; i < k1_rows; ++i) {
        double d = fabs((double)out_ref[i] - (double)out_k1[i]);
        if (d > max_diff) max_diff = d;
    }
    kestrel_streamer_destroy(ks1);
    close(fd_k1_od);
    free(k1_mat);
    free(out_ref);
    free(out_k1);
    printf("GATE_K1 max_abs_diff=%.9f staging_mib=%.3f\n", max_diff, st1.staging_mib);
    if (max_diff > 1e-6) { fprintf(stderr, "GATE K1 FAILED\n"); return 2; }

    /* 2. Create 256 MiB Q4_0x2 matrix on real ext4 (32768 x 14336 = 264.24 MB) */
    const int k3_rows = 32768;
    const size_t k3_bytes = (size_t)k3_rows * row_bytes;
    uint8_t *chunk = (uint8_t *)malloc(4u * 1024u * 1024u);
    fill_deterministic_q4_0x2(chunk, 4u * 1024u * 1024u);
    int fd_w = open(test_file, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd_w < 0) { perror("open 256m write"); return 1; }
    size_t rem = k3_bytes;
    while (rem > 0) {
        size_t n = rem > (4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : rem;
        ssize_t w = write(fd_w, chunk, n);
        if (w <= 0) { perror("write 256m"); return 1; }
        rem -= (size_t)w;
    }
    fsync(fd_w);
    close(fd_w);
    free(chunk);

    int fd_od = open(test_file, O_RDONLY | O_DIRECT);
    if (fd_od < 0) { perror("open 256m O_DIRECT"); unlink(test_file); return 1; }

    float *out_k3 = (float *)calloc((size_t)k3_rows, sizeof(float));
    size_t tile_sizes[3] = {512u * 1024u, 1024u * 1024u, 2048u * 1024u};
    printf("{\n  \"gate_k1_max_abs_diff\": %.9f,\n  \"matrix_bytes\": %zu,\n  \"rounds_per_tile\": %d,\n  \"sweeps\": [\n",
           max_diff, k3_bytes, n_rounds);

    for (int ti = 0; ti < 3; ++ti) {
        KestrelTileStreamer *ks = kestrel_streamer_create(tile_sizes[ti], 2);
        double seq_wall[16], seq_io[16], seq_comp[16];
        double dbl_wall[16], dbl_io[16], dbl_comp[16];
        KestrelStats ss, ds;
        for (int r = 0; r < n_rounds; ++r) {
            if (r % 2 == 0) {
                kestrel_seq_matvec_q4_0x2(ks, fd_od, 0, k3_rows, cols, qx, out_k3, &ss);
                kestrel_stream_matvec_q4_0x2(ks, fd_od, 0, k3_rows, cols, qx, out_k3, &ds);
            } else {
                kestrel_stream_matvec_q4_0x2(ks, fd_od, 0, k3_rows, cols, qx, out_k3, &ds);
                kestrel_seq_matvec_q4_0x2(ks, fd_od, 0, k3_rows, cols, qx, out_k3, &ss);
            }
            seq_wall[r] = ss.wall_ms; seq_io[r] = ss.io_ms; seq_comp[r] = ss.compute_ms;
            dbl_wall[r] = ds.wall_ms; dbl_io[r] = ds.io_ms; dbl_comp[r] = ds.compute_ms;
        }
        /* Compute medians (sort small array) */
        for (int a = 0; a < n_rounds; ++a)
            for (int b = a + 1; b < n_rounds; ++b) {
                if (seq_wall[b] < seq_wall[a]) { double t = seq_wall[a]; seq_wall[a] = seq_wall[b]; seq_wall[b] = t; }
                if (dbl_wall[b] < dbl_wall[a]) { double t = dbl_wall[a]; dbl_wall[a] = dbl_wall[b]; dbl_wall[b] = t; }
                if (seq_io[b] < seq_io[a]) { double t = seq_io[a]; seq_io[a] = seq_io[b]; seq_io[b] = t; }
                if (dbl_io[b] < dbl_io[a]) { double t = dbl_io[a]; dbl_io[a] = dbl_io[b]; dbl_io[b] = t; }
                if (seq_comp[b] < seq_comp[a]) { double t = seq_comp[a]; seq_comp[a] = seq_comp[b]; seq_comp[b] = t; }
                if (dbl_comp[b] < dbl_comp[a]) { double t = dbl_comp[a]; dbl_comp[a] = dbl_comp[b]; dbl_comp[b] = t; }
            }
        int mid = n_rounds / 2;
        double sw = seq_wall[mid], dw = dbl_wall[mid];
        double speedup = sw / dw;
        printf("    {\"tile_kib\": %zu, \"staging_mib\": %.3f, \"n_tiles\": %d, "
               "\"seq_wall_ms\": %.2f, \"seq_io_ms\": %.2f, \"seq_comp_ms\": %.2f, "
               "\"kestrel_wall_ms\": %.2f, \"kestrel_io_ms\": %.2f, \"kestrel_comp_ms\": %.2f, "
               "\"speedup_x\": %.3f}%s\n",
               tile_sizes[ti] / 1024u, ds.staging_mib, ds.n_tiles,
               sw, seq_io[mid], seq_comp[mid],
               dw, dbl_io[mid], dbl_comp[mid],
               speedup, (ti + 1 < 3) ? "," : "");
        kestrel_streamer_destroy(ks);
    }
    printf("  ]\n}\n");

    close(fd_od);
    unlink(test_file);
    free(out_k3);
    free(x_f32);
    lila_q8_32x2_free(qx);
    return 0;
}
