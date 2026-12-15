#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "asi_graph_vm.h"
#include "asi_planner.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int32_t argmax_f32(const float *v, uint32_t n)
{
    int32_t best = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best = (int32_t)i;
        }
    }
    return best;
}

static double peak_rss_mb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
                fclose(f);
                return (double)kb / 1024.0;
            }
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
}

static long major_faults(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
    return 0;
}

static void read_loadavg(char *buf, size_t cap)
{
    buf[0] = '\0';
    FILE *f = fopen("/proc/loadavg", "r");
    if (f) {
        if (fgets(buf, (int)cap, f)) {
            size_t len = strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
                buf[--len] = '\0';
            }
        }
        fclose(f);
    }
}

static void drop_page_cache(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    uint64_t ram_budget_mb = 1024u;
    uint32_t batch_k = 1u;
    uint32_t n_threads = 2u;
    uint32_t max_ctx = 512u;
    int32_t token_id = 9707;
    int32_t ref_argmax = -1;
    int32_t prefill_tok = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_k = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) token_id = (int32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--ref-argmax") == 0 && i + 1 < argc) ref_argmax = (int32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-token") == 0 && i + 1 < argc) prefill_tok = (int32_t)atoi(argv[++i]);
    }

    if (!model_path || batch_k == 0u || batch_k > 64u) {
        fprintf(stderr, "Usage: %s --model <file.asi> --ram-budget-mb <M> --batch <K> [--threads 2] [--token 9707] [--ref-argmax id] [--prefill-token id]\n", argv[0]);
        return 1;
    }

    char load_before[128], load_after[128];
    read_loadavg(load_before, sizeof(load_before));

    drop_page_cache(model_path);

    char err[256] = {0};
    double t_init0 = now_s();
    AsiPlanner *planner = asi_planner_create_ex(model_path, ram_budget_mb, max_ctx, batch_k, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err[0] ? err : "unknown error");
        return 1;
    }
    double init_s = now_s() - t_init0;

    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    AsiGraphVM *vm = asi_planner_vm(planner);
    uint32_t V = cart->config.vocab_size;

    float *logits = (float *)malloc((size_t)batch_k * (size_t)V * sizeof(float));
    if (!logits) {
        fprintf(stderr, "OOM allocating logits (%u * %u floats)\n", batch_k, V);
        asi_planner_free(planner);
        return 1;
    }

    uint32_t pos = 0;
    double prefill_s = 0.0;
    if (prefill_tok >= 0) {
        double tp0 = now_s();
        if (asi_graph_vm_forward_token(vm, prefill_tok, pos, NULL) != 0) {
            fprintf(stderr, "Prefill failed\n");
            free(logits);
            asi_planner_free(planner);
            return 1;
        }
        prefill_s = now_s() - tp0;
        pos = 1;
    }

    AsiPlannerStats pstats_before;
    asi_planner_get_stats(planner, &pstats_before);

    int32_t batch_toks[64];
    for (uint32_t b = 0; b < batch_k; ++b) {
        batch_toks[b] = token_id;
    }

    double t_pass0 = now_s();
    if (asi_graph_vm_forward_batch(vm, batch_toks, batch_k, pos, 1, logits) != 0) {
        fprintf(stderr, "Batch forward failed for K=%u\n", batch_k);
        free(logits);
        asi_planner_free(planner);
        return 1;
    }
    double pass_s = now_s() - t_pass0;

    int32_t argmax0 = argmax_f32(logits, V);
    uint32_t internal_mismatch = 0;
    uint32_t ref_mismatch = 0;
    if (ref_argmax >= 0 && argmax0 != ref_argmax) {
        ref_mismatch++;
    }
    for (uint32_t b = 1; b < batch_k; ++b) {
        int32_t bi = argmax_f32(logits + (size_t)b * (size_t)V, V);
        if (bi != argmax0) internal_mismatch++;
        if (ref_argmax >= 0 && bi != ref_argmax) ref_mismatch++;
    }

    double cold_pct = asi_planner_measure_cold_pagecache(planner);
    AsiPlannerStats pstats;
    asi_planner_get_stats(planner, &pstats);
    read_loadavg(load_after, sizeof(load_after));

    uint64_t pass_total_bytes = pstats.quartz_total_bytes - pstats_before.quartz_total_bytes;
    uint64_t pass_pinned_bytes = pstats.quartz_pinned_hit_bytes - pstats_before.quartz_pinned_hit_bytes;
    uint64_t pass_ring_bytes = pstats.quartz_ring_hit_bytes - pstats_before.quartz_ring_hit_bytes;
    uint64_t pass_ssd_bytes = pstats.ssd_bytes_read - pstats_before.ssd_bytes_read;
    uint64_t pass_ssd_ns = pstats.ssd_read_ns - pstats_before.ssd_read_ns;

    double quartz_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_pinned_bytes / (double)pass_total_bytes) : 0.0;
    double ring_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_ring_bytes / (double)pass_total_bytes) : 0.0;
    double ssd_mb_s = (pass_ssd_ns > 0)
        ? (((double)pass_ssd_bytes / (1024.0 * 1024.0)) / ((double)pass_ssd_ns * 1e-9)) : 0.0;

    printf("P1_RESULT K=%u V=%u init_s=%.4f prefill_s=%.4f pass_s=%.4f s_per_slot=%.4f slots_per_s=%.4f "
           "argmax0=%d internal_mismatch=%u ref_mismatch=%u "
           "pinned_demanded_bytes=%llu total_demanded_bytes=%llu quartz_byte_hit_pct=%.4f%% "
           "ring_hit_bytes=%llu ring_byte_hit_pct=%.4f%% "
           "ssd_mb=%.2f ssd_mb_s=%.1f vmhwm_mb=%.1f majflt=%ld cold_pagecache_pct=%.2f%% "
           "pinned_mb=%.1f total_weights_mb=%.1f o_direct=%u "
           "load_before=\"%s\" load_after=\"%s\"\n",
           batch_k, V, init_s, prefill_s, pass_s, pass_s / (double)batch_k, (double)batch_k / pass_s,
           argmax0, internal_mismatch, ref_mismatch,
           (unsigned long long)pass_pinned_bytes, (unsigned long long)pass_total_bytes, quartz_byte_hit_pct,
           (unsigned long long)pass_ring_bytes, ring_byte_hit_pct,
           (double)pass_ssd_bytes / (1024.0 * 1024.0), ssd_mb_s,
           peak_rss_mb(), major_faults(), cold_pct,
           (double)pstats.quartz_pinned_bytes / (1024.0 * 1024.0),
           (double)pstats.total_weights_bytes / (1024.0 * 1024.0),
           pstats.o_direct_active,
           load_before, load_after);

    free(logits);
    asi_planner_free(planner);
    return (internal_mismatch == 0 && ref_mismatch == 0) ? 0 : 2;
}
