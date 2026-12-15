#include "asi_planner.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "engine_v27/asi/asi_cpu.h"
#include "engine_v27/asi/asi_v2.h"

#define WAFER_RING_SLOTS     16u
#define WAFER_RING_SLOT_SIZE (2u * 1024u * 1024u) /* 16 * 2 MiB = 32 MiB */
#define WAFER_OD_ALIGN       4096u
#define EMBED_CACHE_ROWS     1024u
#define LARGE_PQ_CAP         8u
#define LARGE_PREFETCH_MAX   (128ULL * 1024ULL * 1024ULL) /* skip >128 MiB from lookahead */

typedef struct {
    int32_t  weight_idx;
    uint8_t *buf;         /* 4096-aligned base */
    size_t   buf_cap;
    const uint8_t *ptr;   /* buf + alignment_slop */
    int      ready;       /* 1 if loaded, 0 if pending/empty */
    int      in_flight;   /* 1 if worker is reading */
    int      pin_count;
    uint64_t lru_tick;
} WaferSlot;

typedef struct {
    int32_t  token_id;
    uint8_t *row_data;
    uint64_t lru_tick;
    int      valid;
} EmbedCacheEntry;

struct AsiPlanner {
    char           *asi_path;
    AsiV2Cartridge  cart;
    int             owns_meta_bufs; /* 1 in Larger-than-RAM mode (no full-file mmap) */
    uint8_t        *meta_blob;      /* Holds non-weight sections (tokenizer, graph, sieve) */
    size_t          meta_blob_size;
    AsiV2TensorEntry *tensors_copy;
    AsiV2SectionEntry *sections_copy;

    AsiPlannerStats stats;
    AsiGraphVM     *vm;
    int             mmap_stream;

    /* Quartz Runner: pinned buffers per tensor (NULL if cold) */
    uint8_t       **pinned_ptrs;
    uint8_t       **pinned_raw_ptrs;
    int32_t         embed_tensor_idx;

    /* Small Quartz token_embd row cache (for Larger-than-RAM) */
    EmbedCacheEntry *embed_cache;
    size_t           embed_row_bytes;
    uint8_t         *embed_od_tmp;
    size_t           embed_od_tmp_cap;
    uint64_t         embed_tick;
    pthread_mutex_t  embed_mu;

    /* Wafer-Stream: O_DIRECT fd + QD=16 <=32 MiB ring buffer + async worker */
    int              direct_fd;
    uint64_t         weights_file_base; /* file offset of weights_data */
    WaferSlot        ring[WAFER_RING_SLOTS];
    struct {
        uint8_t       *buf;
        size_t         cap;
        const uint8_t *ptr;
        int32_t        widx;
        int            ready;
        int            in_flight;
        int            pin_count;
        uint64_t       lru_tick;
    } large_slots[4];                   /* staging buffers for cold tensors > 2 MiB */
    uint64_t         ring_tick;

    /* Async prefetch queue for <= 2 MiB ring */
    int32_t          pq[WAFER_RING_SLOTS];
    uint32_t         pq_head;
    uint32_t         pq_tail;
    uint32_t         pq_count;
    int              io_stop;
    pthread_t        io_thread;
    int              io_thread_started;

    /* Async prefetch queue for > 2 MiB large_slots */
    int32_t          large_pq[LARGE_PQ_CAP];
    uint32_t         large_pq_head;
    uint32_t         large_pq_tail;
    uint32_t         large_pq_count;
    pthread_t        large_io_thread;
    int              large_io_thread_started;
    pthread_cond_t   large_io_cv;

    pthread_mutex_t  io_mu;
    pthread_cond_t   io_cv;
    pthread_cond_t   io_done_cv;

    AsiTelBus       *tel_bus;
    uint32_t         tel_session_id;
};

#include "asi_telemetry.h"

static void planner_emit_storage(AsiPlanner *p, uint32_t op, uint64_t dur_ns)
{
    if (!p || !asi_tel_wants(p->tel_bus, ASI_TEL_CAT_STORAGE)) return;
    AsiTelEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.dur_ns = dur_ns;