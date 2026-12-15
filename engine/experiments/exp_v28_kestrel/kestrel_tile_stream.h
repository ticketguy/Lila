#ifndef KESTREL_TILE_STREAM_H
#define KESTREL_TILE_STREAM_H

#include <stddef.h>
#include <stdint.h>
#include "q4k.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *slot[2];
    size_t slot_cap;      /* 4096-aligned capacity per slot (bytes) */
    size_t tile_bytes;    /* target payload bytes per tile */
    int n_threads;

    /* Persistent I/O worker state */
    void *impl;
} KestrelTileStreamer;

typedef struct {
    double wall_ms;
    double io_ms;
    double compute_ms;
    double staging_mib;
    int n_tiles;
    uint64_t bytes_read;
} KestrelStats;

KestrelTileStreamer *kestrel_streamer_create(size_t tile_bytes, int n_threads);
void kestrel_streamer_destroy(KestrelTileStreamer *ks);

/* Double-buffered O_DIRECT row-tile matvec (overlaps SSD pread with Q4_0x2 AVX2 dot4). */
int kestrel_stream_matvec_q4_0x2(KestrelTileStreamer *ks,
                                 int fd_odirect,
                                 uint64_t file_offset,
                                 int rows,
                                 int cols,
                                 const LilaQ8_32x2Block *qx,
                                 float *out,
                                 KestrelStats *stats_out);

/* Single-buffer sequential O_DIRECT baseline (read tile -> compute tile) for fair A/B. */
int kestrel_seq_matvec_q4_0x2(KestrelTileStreamer *ks,
                              int fd_odirect,
                              uint64_t file_offset,
                              int rows,
                              int cols,
                              const LilaQ8_32x2Block *qx,
                              float *out,
                              KestrelStats *stats_out);

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_TILE_STREAM_H */
