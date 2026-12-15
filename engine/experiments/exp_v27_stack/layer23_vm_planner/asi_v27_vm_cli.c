#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "asi_graph_vm.h"
#include "asi_planner.h"
#include "engine_v27/asi/asi_tokenizer.h"

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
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

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *prompt = "The capital of France is";
    const char *tokens_str = NULL;
    const char *sieve_str = "off";
    uint32_t sieve_k = 2048u;
    uint32_t max_tokens = 64u;
    uint32_t max_ctx = 512u;
    uint64_t ram_budget_mb = 0u;
    uint32_t force_batch = 0u;
    uint32_t n_threads = 0u;
    int check_pagecache = 0;
    int dump_logits = 0;
    int mmap_stream = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_str = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) force_batch = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--sieve") == 0 && i + 1 < argc) sieve_str = argv[++i];
        else if (strcmp(argv[i], "--sieve-k") == 0 && i + 1 < argc) sieve_k = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--check-pagecache") == 0) check_pagecache = 1;
        else if (strcmp(argv[i], "--dump-logits") == 0) dump_logits = 1;
        else if (strcmp(argv[i], "--mmap-stream") == 0) mmap_stream = 1;
    }

    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <file.asi> [--prompt <str> | --tokens id1,id2] [--max-tokens N] [--ram-budget-mb M] [--batch B] [--threads T] [--sieve off|1bit1024|2bit1024] [--check-pagecache] [--dump-logits]\n", argv[0]);
        return 1;
    }

    char err[256] = {0};
    double t_init0 = now_ms();
    AsiPlanner *planner = asi_planner_create_ex(model_path, ram_budget_mb, max_ctx, force_batch, n_threads, mmap_stream, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err[0] ? err : "unknown error");
        return 1;
    }
    double init_ms = now_ms() - t_init0;

    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    AsiGraphVM *vm = asi_planner_vm(planner);
    AsiPlannerStats pstats;
    asi_planner_get_stats(planner, &pstats);

    LilaLhcMode smode = lila_lhc_parse_mode(sieve_str);
    if (smode != LILA_LHC_MODE_OFF) {
        if (asi_graph_vm_enable_sieve(vm, smode, sieve_k) != 0) {
            fprintf(stderr, "Warning: Sieve LM head disabled (incompatible hidden_size or error)\n");
        }
    }

    /* Tokenize prompt */
    int32_t prompt_toks[512];
    uint32_t n_prompt = 0;
    LilaAsiTokenizer *tok = NULL;
    if (tokens_str) {
        char *dup = strdup(tokens_str);
        char *save = NULL;
        for (char *p = strtok_r(dup, ",", &save); p && n_prompt < 512; p = strtok_r(NULL, ",", &save)) {
            prompt_toks[n_prompt++] = (int32_t)atoi(p);
        }
        free(dup);
    } else {
        const AsiV2SectionEntry *tsec = asi_v2_find_section(cart, ASI_SEC_TOKENIZER);
        if (tsec && cart->base) {
            tok = lila_asi_tok_create_from_json((const char *)(cart->base + tsec->offset), (size_t)tsec->size);
        }
        if (tok) {
            int32_t enc = lila_asi_tok_encode(tok, prompt, strlen(prompt), 0u, prompt_toks, 512u);
            if (enc > 0) n_prompt = (uint32_t)enc;
        }
        if (n_prompt == 0) {
            prompt_toks[0] = 1;
            n_prompt = 1;
        }
    }

    uint32_t V = cart->config.vocab_size;
    uint32_t run_B = (force_batch > 0) ? force_batch : 1u;
    float *logits = (float *)malloc((size_t)run_B * V * sizeof(float));
    int32_t *gen_toks = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    if (!logits || !gen_toks) {
        fprintf(stderr, "OOM allocating logits\n");
        asi_planner_free(planner);
        return 1;
    }

    /* Prefill prompt */
    uint32_t pos = 0;
    double t_prefill0 = now_ms();
    for (uint32_t i = 0; i < n_prompt; ++i) {
        float *out = (i + 1u == n_prompt) ? logits : NULL;
        if (asi_graph_vm_forward_token(vm, prompt_toks[i], pos, out) != 0) {
            fprintf(stderr, "Prefill failed at pos %u\n", pos);
            return 1;
        }
        pos++;
    }
    double prefill_ms = now_ms() - t_prefill0;

    if (dump_logits) {
        printf("LOGITS:");
        for (uint32_t i = 0; i < V; ++i) {
            printf("%s%.7g", (i == 0) ? "" : ",", logits[i]);
        }
        printf("\n");
    }

    /* Greedy decode */
    int32_t next_tok = argmax_f32(logits, V);
    int32_t branch_toks[16];
    uint32_t branch_mismatch = 0;

    double diebing_ms = 0.0;
    uint32_t diebing_passes = 0;
    double t_dec0 = now_ms();
    for (uint32_t step = 0; step < max_tokens; ++step) {
        gen_toks[step] = next_tok;
        if (step + 1u >= max_tokens) break;

        if (run_B > 1u && run_B <= 16u) {
            for (uint32_t b = 0; b < run_B; ++b) branch_toks[b] = next_tok;
            double tb0 = now_ms();
            if (asi_graph_vm_forward_batch(vm, branch_toks, run_B, pos, 1, logits) != 0) {
                fprintf(stderr, "Die-Bing batch failed at step %u\n", step);
                return 1;
            }
            diebing_ms += now_ms() - tb0;
            diebing_passes++;
            int32_t b0 = argmax_f32(logits, V);
            for (uint32_t b = 1; b < run_B; ++b) {
                int32_t bi = argmax_f32(logits + (size_t)b * V, V);
                if (bi != b0) branch_mismatch++;
            }
            /* Commit state for pos */
            if (asi_graph_vm_forward_token(vm, next_tok, pos, logits) != 0) {
                fprintf(stderr, "Decode commit failed at step %u\n", step);
                return 1;
            }
        } else {
            if (asi_graph_vm_forward_token(vm, next_tok, pos, logits) != 0) {
                fprintf(stderr, "Decode failed at step %u\n", step);
                return 1;
            }
        }
        pos++;
        next_tok = argmax_f32(logits, V);
    }
    double dec_ms = now_ms() - t_dec0;

    double cold_pct = 0.0;
    if (check_pagecache) {
        cold_pct = asi_planner_measure_cold_pagecache(planner);
    }
    asi_planner_get_stats(planner, &pstats);
    AsiGraphVmStats vstats;
    asi_graph_vm_get_stats(vm, &vstats);

    double quartz_hit_pct = (pstats.quartz_lookups > 0)
        ? (100.0 * (double)pstats.quartz_hits / (double)pstats.quartz_lookups) : 100.0;
    double ssd_mb_s = (pstats.ssd_read_ns > 0)
        ? (((double)pstats.ssd_bytes_read / (1024.0 * 1024.0)) / ((double)pstats.ssd_read_ns * 1e-9)) : 0.0;
    printf("PLANNER mode=%s file_mb=%.1f active_mb_tok=%.1f host_avail_mb=%.1f budget_mb=%.1f weights_mb=%.1f pinned_mb=%.1f ring_mb=%.1f pinned=%u cold=%u o_direct=%u ssd_mb=%.2f ssd_mb_s=%.1f quartz_hit_pct=%.2f%% cold_pagecache_pct=%.2f%%\n",
           pstats.mode == ASI_PLAN_IN_RAM ? "IN_RAM" : "LARGER_THAN_RAM",
           (double)pstats.file_size_bytes / (1024.0 * 1024.0),
           (double)pstats.active_bytes_per_token / (1024.0 * 1024.0),
           (double)pstats.host_mem_avail_bytes / (1024.0 * 1024.0),
           (double)pstats.ram_budget_bytes / (1024.0 * 1024.0),
           (double)pstats.total_weights_bytes / (1024.0 * 1024.0),
           (double)pstats.quartz_pinned_bytes / (1024.0 * 1024.0),
           (double)pstats.wafer_ring_bytes / (1024.0 * 1024.0),
           pstats.n_tensors_pinned, pstats.n_tensors_cold,
           pstats.o_direct_active,
           (double)pstats.ssd_bytes_read / (1024.0 * 1024.0),
           ssd_mb_s, quartz_hit_pct, cold_pct);
    printf("VM graph_src=%s nodes=%u slots=%u B=%u init_ms=%.1f prefill_ms=%.1f decode_ms=%.1f decode_tok_s=%.2f vmhwm_mb=%.1f majflt=%ld branch_mismatch=%u\n",
           vstats.graph_from_section ? "ASIG0002" : "AUTO_CONSTRUCT",
           vstats.n_nodes, vstats.n_slots, run_B, init_ms, prefill_ms, dec_ms,
           (max_tokens > 1 && dec_ms > 0.0) ? ((double)(max_tokens - 1u) * 1000.0 / dec_ms) : 0.0,
           peak_rss_mb(), major_faults(), branch_mismatch);
    if (diebing_passes > 0 && diebing_ms > 0.0) {
        double s_per_pass = (diebing_ms / (double)diebing_passes) / 1000.0;
        printf("DIEBING B=%u passes=%u pass_ms=%.1f s_per_pass=%.3f branch_tok_s=%.4f\n",
               run_B, diebing_passes, diebing_ms / (double)diebing_passes, s_per_pass, (double)run_B / s_per_pass);
    }

    printf("TOKENS:");
    for (uint32_t i = 0; i < max_tokens; ++i) {
        printf("%s%d", (i == 0) ? "" : ",", gen_toks[i]);
    }
    printf("\n");

    if (tok) {
        char dec_buf[4096];
        int32_t dn = lila_asi_tok_decode(tok, gen_toks, max_tokens, dec_buf, sizeof(dec_buf));
        if (dn > 0) printf("TEXT:%s\n", dec_buf);
        lila_asi_tok_free(tok);
    }

    free(logits);
    free(gen_toks);
    asi_planner_free(planner);
    return 0;
}
