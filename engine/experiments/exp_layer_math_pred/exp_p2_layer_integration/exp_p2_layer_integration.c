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
#include "engine_v27/asi/asi_tokenizer.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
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
    if (getrusage(RUSAGE_SELF, &ru) == 0) return (double)ru.ru_maxrss / 1024.0;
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

static double cosine_f32(const float *a, const float *b, uint32_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double x = (double)a[i];
        double y = (double)b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    double denom = sqrt(na) * sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

typedef struct {
    int32_t id;
    float   val;
} TopEntry;

static void get_top16(const float *logits, uint32_t V, TopEntry out[16], float *out_margin)
{
    for (int k = 0; k < 16; ++k) {
        out[k].id = -1;
        out[k].val = -1e30f;
    }
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (v > out[15].val) {
            int pos = 15;
            while (pos > 0 && v > out[pos - 1].val) {
                out[pos] = out[pos - 1];
                pos--;
            }
            out[pos].id = (int32_t)i;
            out[pos].val = v;
        }
    }
    if (out_margin) {
        *out_margin = out[0].val - out[1].val;
    }
}

static int in_topk(int32_t target, const TopEntry top[16], int k)
{
    for (int i = 0; i < k; ++i) {
        if (top[i].id == target) return 1;
    }
    return 0;
}

static double top16_overlap(const TopEntry a[16], const TopEntry b[16])
{
    int hits = 0;
    for (int i = 0; i < 16; ++i) {
        if (a[i].id >= 0 && in_topk(a[i].id, b, 16)) hits++;
    }
    return (double)hits / 16.0;
}

typedef struct {
    float   *buf;      /* [(n_layers + 1) * H] */
    uint32_t n_layers;
    uint32_t H;
    uint32_t captured_mask; /* count of layers captured */
} TokenTapBuf;

static void on_layer_tap(void *ctx, uint32_t layer_idx, const float *h, uint32_t H, uint32_t B)
{
    (void)B;
    TokenTapBuf *tb = (TokenTapBuf *)ctx;
    if (!tb || !tb->buf || layer_idx > tb->n_layers || H != tb->H) return;
    memcpy(tb->buf + (size_t)layer_idx * (size_t)H, h, (size_t)H * sizeof(float));
    tb->captured_mask++;
}

static const char *PROSE_TEXT =
    "The rapid evolution of large language models has transformed how software systems "
    "process structured and unstructured knowledge across distributed storage tiers. "
    "When streaming weights directly from solid-state drives under strict memory budgets, "
    "every layer skipped without losing prediction fidelity translates directly into lower "
    "latency and reduced I/O bandwidth pressure across the entire inference pipeline.";

static const char *CODE_TEXT =
    "static int compute_residual_step(const float *h_curr, const float *h_prev, "
    "float alpha, float *h_out, size_t dim) {\n"
    "    if (!h_curr || !h_prev || !h_out || dim == 0) return -1;\n"
    "    for (size_t i = 0; i < dim; ++i) {\n"
    "        float delta = h_curr[i] - h_prev[i];\n"
    "        h_out[i] = h_curr[i] + alpha * delta;\n"
    "    }\n"
    "    return 0;\n"
    "}\n";

static const char *JSON_TEXT =
    "{\"experiment\":\"exp_p2_layer_integration\",\"status\":\"running\","
    "\"hardware\":{\"cpu\":\"i5-5300U\",\"cores\":[0,2],\"simd\":\"avx2\"},"
    "\"metrics\":{\"top1_match\":0.968,\"top5_match\":0.992,\"cosine\":0.994,"
    "\"ssd_bytes_saved_pct\":25.0,\"o_direct\":true},\"tags\":[\"prose\",\"code\",\"json\"]}";

typedef struct {
    int32_t  token_id;
    uint32_t pos;
    int      domain; /* 0=Prose, 1=Code, 2=JSON */
    int      is_cal;
} EvalSample;

typedef struct {
    int32_t  top1;
    TopEntry top16[16];
    float    margin;
    double   cos_final;
} ProbeMetrics;

static void compute_layer_bytes(const AsiV2Cartridge *cart, uint32_t n_layers,
                                uint64_t *layer_bytes, uint64_t *total_layer_bytes,
                                uint64_t *non_layer_bytes)
{
    memset(layer_bytes, 0, (size_t)n_layers * sizeof(uint64_t));
    *total_layer_bytes = 0;
    *non_layer_bytes = 0;
    for (uint32_t i = 0; i < cart->n_tensors; ++i) {
        const AsiV2TensorEntry *te = &cart->tensors[i];
        uint32_t lidx = 0;
        if (sscanf(te->name, "blk.%u.", &lidx) == 1 && lidx < n_layers) {
            layer_bytes[lidx] += te->data_size;
            *total_layer_bytes += te->data_size;
        } else {
            *non_layer_bytes += te->data_size;
        }
    }
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *mode_str = "08b";
    uint64_t ram_budget_mb = 1024u;
    uint32_t n_threads = 2u;
    uint32_t max_ctx = 256u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_str = argv[++i];
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
    }

    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <file.asi> --mode <08b|27b> --ram-budget-mb <M> [--threads 2]\n", argv[0]);
        return 1;
    }

    int is_27b = (strcmp(mode_str, "27b") == 0);
    const uint32_t probes_08b[8] = {4, 8, 12, 16, 18, 20, 22, 24};
    const uint32_t probes_27b[8] = {16, 24, 32, 40, 48, 56, 60, 64};
    const uint32_t *probes = is_27b ? probes_27b : probes_08b;
    const uint32_t n_probes = 8;
    const uint32_t windows[3] = {1, 2, 4};
    const uint32_t n_win = 3;

    char load_before[128], load_after[128];
    read_loadavg(load_before, sizeof(load_before));
    drop_page_cache(model_path);

    char err[256] = {0};
    double t_init0 = now_s();
    /* max_batch = 32 so we can evaluate up to 29 probe vectors in ONE output.weight pass */
    AsiPlanner *planner = asi_planner_create_ex(model_path, ram_budget_mb, max_ctx, 32u, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err[0] ? err : "unknown");
        return 1;
    }
    double init_s = now_s() - t_init0;

    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    AsiGraphVM *vm = asi_planner_vm(planner);
    uint32_t n_layers = cart->config.n_layers;
    uint32_t H = cart->config.hidden_size;
    uint32_t V = cart->config.vocab_size;

    /* Tokenize Prose, Code, JSON */
    const AsiV2SectionEntry *tsec = asi_v2_find_section(cart, ASI_SEC_TOKENIZER);
    LilaAsiTokenizer *tok = (tsec && cart->base)
        ? lila_asi_tok_create_from_json((const char *)(cart->base + tsec->offset), (size_t)tsec->size)
        : NULL;
    if (!tok) {
        fprintf(stderr, "Tokenizer load failed\n");
        asi_planner_free(planner);
        return 1;
    }

    int32_t dom_toks[3][128];
    int32_t dom_len[3] = {0, 0, 0};
    const char *dom_texts[3] = {PROSE_TEXT, CODE_TEXT, JSON_TEXT};
    for (int d = 0; d < 3; ++d) {
        dom_len[d] = lila_asi_tok_encode(tok, dom_texts[d], strlen(dom_texts[d]), 0u, dom_toks[d], 128u);
        if (dom_len[d] <= 0) {
            fprintf(stderr, "Tokenize failed for domain %d\n", d);
            lila_asi_tok_free(tok);
            asi_planner_free(planner);
            return 1;
        }
    }
    lila_asi_tok_free(tok);

    /* Build sample schedule:
     * 0.8B: 16 cal (6 Prose + 5 Code + 5 JSON) + 64 eval (22 Prose + 21 Code + 21 JSON) = 80 tokens
     * 27B:   3 cal (1 Prose + 1 Code + 1 JSON) +  6 eval ( 2 Prose +  2 Code +  2 JSON) =  9 tokens */
    uint32_t cal_per_dom[3]  = { is_27b ? 1u : 6u,  is_27b ? 1u : 5u,  is_27b ? 1u : 5u };
    uint32_t eval_per_dom[3] = { is_27b ? 2u : 22u, is_27b ? 2u : 21u, is_27b ? 2u : 21u };

    EvalSample samples[96];
    uint32_t n_samples = 0;
    uint32_t n_cal = 0, n_eval = 0;
    for (int d = 0; d < 3; ++d) {
        uint32_t need = cal_per_dom[d] + eval_per_dom[d];
        if ((int32_t)need > dom_len[d]) {
            fprintf(stderr, "Domain %d only has %d tokens, need %u\n", d, dom_len[d], need);
            asi_planner_free(planner);
            return 1;
        }
        for (uint32_t k = 0; k < need; ++k) {
            samples[n_samples].token_id = dom_toks[d][k];
            samples[n_samples].pos = k;
            samples[n_samples].domain = d;
            samples[n_samples].is_cal = (k < cal_per_dom[d]) ? 1 : 0;
            if (samples[n_samples].is_cal) n_cal++;
            else n_eval++;
            n_samples++;
        }
    }

    printf("P2_CONFIG mode=%s n_layers=%u H=%u V=%u n_samples=%u (cal=%u eval=%u) dom_toks=[%d,%d,%d] init_s=%.4f\n",
           mode_str, n_layers, H, V, n_samples, n_cal, n_eval, dom_len[0], dom_len[1], dom_len[2], init_s);

    /* Allocate pinned layer hidden-state buffers for all samples: n_samples * (n_layers + 1) * H */
    size_t per_tok_floats = (size_t)(n_layers + 1u) * (size_t)H;
    float *all_h = (float *)malloc(n_samples * per_tok_floats * sizeof(float));
    if (!all_h) {
        fprintf(stderr, "OOM allocating all_h\n");
        asi_planner_free(planner);
        return 1;
    }

    TokenTapBuf tb;
    tb.n_layers = n_layers;
    tb.H = H;
    asi_graph_vm_set_layer_tap(vm, on_layer_tap, &tb);

    AsiPlannerStats pstats_before;
    asi_planner_get_stats(planner, &pstats_before);

    double t_fwd0 = now_s();
    int prev_dom = -1;
    for (uint32_t s = 0; s < n_samples; ++s) {
        if (samples[s].domain != prev_dom) {
            asi_graph_vm_reset(vm);
            prev_dom = samples[s].domain;
        }
        tb.buf = all_h + (size_t)s * per_tok_floats;
        tb.captured_mask = 0;
        double ts0 = now_s();
        if (asi_graph_vm_forward_token(vm, samples[s].token_id, samples[s].pos, NULL) != 0) {
            fprintf(stderr, "Forward failed at sample %u\n", s);
            free(all_h);
            asi_planner_free(planner);
            return 1;
        }
        if (is_27b || s == 0) {
            printf("P2_PASS sample=%u dom=%d pos=%u tok=%d is_cal=%d tapped=%u/%u time_s=%.3f\n",
                   s, samples[s].domain, samples[s].pos, samples[s].token_id, samples[s].is_cal,
                   tb.captured_mask, n_layers + 1u, now_s() - ts0);
            fflush(stdout);
        }
    }
    double fwd_s = now_s() - t_fwd0;
    asi_graph_vm_set_layer_tap(vm, NULL, NULL);

    AsiPlannerStats pstats_after_fwd;
    asi_planner_get_stats(planner, &pstats_after_fwd);
    double cold_pct = asi_planner_measure_cold_pagecache(planner);

    /* Calibrate optimal scalar c_{p, w} ONLY on is_cal == 1 samples:
     * c = sum(dot(h_final - h_L, h_L - h_{L-w})) / sum(dot(h_L - h_{L-w}, h_L - h_{L-w})) */
    double c_opt[8][3];
    for (uint32_t p = 0; p < n_probes; ++p) {
        uint32_t L = probes[p];
        for (uint32_t wi = 0; wi < n_win; ++wi) {
            uint32_t w = windows[wi];
            if (L == n_layers || L < w) {
                c_opt[p][wi] = 0.0;
                continue;
            }
            double num = 0.0, den = 0.0;
            for (uint32_t s = 0; s < n_samples; ++s) {
                if (!samples[s].is_cal) continue;
                const float *base = all_h + (size_t)s * per_tok_floats;
                const float *h_fin = base + (size_t)n_layers * H;
                const float *h_L   = base + (size_t)L * H;
                const float *h_Lw  = base + (size_t)(L - w) * H;
                for (uint32_t i = 0; i < H; ++i) {
                    double d = (double)h_L[i] - (double)h_Lw[i];
                    double r = (double)h_fin[i] - (double)h_L[i];
                    num += r * d;
                    den += d * d;
                }
            }
            c_opt[p][wi] = (den > 1e-12) ? (num / den) : 0.0;
        }
    }

    printf("\n=== CALIBRATED SCALARS c_opt (cal=%u tokens) ===\n", n_cal);
    for (uint32_t p = 0; p + 1 < n_probes; ++p) {
        printf("L=%2u: c(w=1)=%+.4f  c(w=2)=%+.4f  c(w=4)=%+.4f\n",
               probes[p], c_opt[p][0], c_opt[p][1], c_opt[p][2]);
    }

    /* Evaluate all probes in batched head calls:
     * Per sample: 8 raw probes + 7*3=21 extrap probes = 29 vectors (<= 32 max_batch!) */
    const uint32_t n_extrap = (n_probes - 1u) * n_win; /* 21 */
    const uint32_t n_vecs_per_tok = n_probes + n_extrap; /* 29 */
    float *probe_h = (float *)malloc((size_t)n_vecs_per_tok * (size_t)H * sizeof(float));
    float *probe_logits = (float *)malloc((size_t)n_vecs_per_tok * (size_t)V * sizeof(float));
    ProbeMetrics *all_metrics = (ProbeMetrics *)calloc((size_t)n_samples * (size_t)n_vecs_per_tok, sizeof(ProbeMetrics));
    if (!probe_h || !probe_logits || !all_metrics) {
        fprintf(stderr, "OOM allocating probe buffers\n");
        free(probe_h); free(probe_logits); free(all_metrics); free(all_h);
        asi_planner_free(planner);
        return 1;
    }

    double t_head0 = now_s();
    for (uint32_t s = 0; s < n_samples; ++s) {
        const float *base = all_h + (size_t)s * per_tok_floats;
        const float *h_fin = base + (size_t)n_layers * H;

        /* Pack raw probes [0 .. 7] */
        for (uint32_t p = 0; p < n_probes; ++p) {
            const float *h_L = base + (size_t)probes[p] * H;
            memcpy(probe_h + (size_t)p * H, h_L, (size_t)H * sizeof(float));
            all_metrics[s * n_vecs_per_tok + p].cos_final = cosine_f32(h_L, h_fin, H);
        }
        /* Pack extrap probes [8 .. 28] */
        for (uint32_t p = 0; p + 1 < n_probes; ++p) {
            uint32_t L = probes[p];
            const float *h_L = base + (size_t)L * H;
            for (uint32_t wi = 0; wi < n_win; ++wi) {
                uint32_t idx = n_probes + p * n_win + wi;
                uint32_t w = windows[wi];
                float *dst = probe_h + (size_t)idx * H;
                if (L >= w) {
                    const float *h_Lw = base + (size_t)(L - w) * H;
                    float c = (float)c_opt[p][wi];
                    for (uint32_t i = 0; i < H; ++i) {
                        dst[i] = h_L[i] + c * (h_L[i] - h_Lw[i]);
                    }
                } else {
                    memcpy(dst, h_L, (size_t)H * sizeof(float));
                }
                all_metrics[s * n_vecs_per_tok + idx].cos_final = cosine_f32(dst, h_fin, H);
            }
        }

        if (asi_graph_vm_eval_head_batch(vm, probe_h, n_vecs_per_tok, probe_logits) != 0) {
            fprintf(stderr, "eval_head_batch failed at sample %u\n", s);
            free(probe_h); free(probe_logits); free(all_metrics); free(all_h);
            asi_planner_free(planner);
            return 1;
        }

        for (uint32_t q = 0; q < n_vecs_per_tok; ++q) {
            ProbeMetrics *pm = &all_metrics[s * n_vecs_per_tok + q];
            get_top16(probe_logits + (size_t)q * V, V, pm->top16, &pm->margin);
            pm->top1 = pm->top16[0].id;
        }
    }
    double head_s = now_s() - t_head0;

    /* Print Held-Out Accuracy Table */
    printf("\n=== HELD-OUT EVALUATION (eval=%u unseen tokens) ===\n", n_eval);
    printf("Method      |  L | Top1%%  | Top5%%  | Top1In16%% | Top16Rec%% | Cos(h,hF) | MeanTau\n");
    printf("------------|----|--------|--------|-----------|-----------|-----------|--------\n");

    for (uint32_t p = 0; p < n_probes; ++p) {
        double top1_hits = 0, top5_hits = 0, t1_16_hits = 0, t16_rec = 0, cos_sum = 0, tau_sum = 0;
        for (uint32_t s = 0; s < n_samples; ++s) {
            if (samples[s].is_cal) continue;
            const ProbeMetrics *ref = &all_metrics[s * n_vecs_per_tok + (n_probes - 1u)];
            const ProbeMetrics *pm  = &all_metrics[s * n_vecs_per_tok + p];
            if (pm->top1 == ref->top1) top1_hits += 1.0;
            if (in_topk(ref->top1, pm->top16, 5)) top5_hits += 1.0;
            if (in_topk(ref->top1, pm->top16, 16)) t1_16_hits += 1.0;
            t16_rec += top16_overlap(pm->top16, ref->top16);
            cos_sum += pm->cos_final;
            tau_sum += pm->margin;
        }
        printf("RawLogit    | %2u | %5.1f%% | %5.1f%% |   %5.1f%%  |   %5.1f%%  |  %.4f   | %6.2f\n",
               probes[p],
               100.0 * top1_hits / n_eval, 100.0 * top5_hits / n_eval,
               100.0 * t1_16_hits / n_eval, 100.0 * t16_rec / n_eval,
               cos_sum / n_eval, tau_sum / n_eval);

        if (p + 1 < n_probes) {
            for (uint32_t wi = 0; wi < n_win; ++wi) {
                uint32_t idx = n_probes + p * n_win + wi;
                top1_hits = top5_hits = t1_16_hits = t16_rec = cos_sum = tau_sum = 0;
                for (uint32_t s = 0; s < n_samples; ++s) {
                    if (samples[s].is_cal) continue;
                    const ProbeMetrics *ref = &all_metrics[s * n_vecs_per_tok + (n_probes - 1u)];
                    const ProbeMetrics *pm  = &all_metrics[s * n_vecs_per_tok + idx];
                    if (pm->top1 == ref->top1) top1_hits += 1.0;
                    if (in_topk(ref->top1, pm->top16, 5)) top5_hits += 1.0;
                    if (in_topk(ref->top1, pm->top16, 16)) t1_16_hits += 1.0;
                    t16_rec += top16_overlap(pm->top16, ref->top16);
                    cos_sum += pm->cos_final;
                    tau_sum += pm->margin;
                }
                printf("Extrap(w=%u) | %2u | %5.1f%% | %5.1f%% |   %5.1f%%  |   %5.1f%%  |  %.4f   | %6.2f\n",
                       windows[wi], probes[p],
                       100.0 * top1_hits / n_eval, 100.0 * top5_hits / n_eval,
                       100.0 * t1_16_hits / n_eval, 100.0 * t16_rec / n_eval,
                       cos_sum / n_eval, tau_sum / n_eval);
            }
        }
    }

    if (is_27b) {
        printf("\n=== 27B ALL-9 POSITIONS RAW LOGIT-LENS (n=%u) ===\n", n_samples);
        printf("Method      |  L | Top1%%  | Top5%%  | Top1In16%% | Top16Rec%% | Cos(h,hF) | MeanTau\n");
        printf("------------|----|--------|--------|-----------|-----------|-----------|--------\n");
        for (uint32_t p = 0; p < n_probes; ++p) {
            double top1_hits = 0, top5_hits = 0, t1_16_hits = 0, t16_rec = 0, cos_sum = 0, tau_sum = 0;
            for (uint32_t s = 0; s < n_samples; ++s) {
                const ProbeMetrics *ref = &all_metrics[s * n_vecs_per_tok + (n_probes - 1u)];
                const ProbeMetrics *pm  = &all_metrics[s * n_vecs_per_tok + p];
                if (pm->top1 == ref->top1) top1_hits += 1.0;
                if (in_topk(ref->top1, pm->top16, 5)) top5_hits += 1.0;
                if (in_topk(ref->top1, pm->top16, 16)) t1_16_hits += 1.0;
                t16_rec += top16_overlap(pm->top16, ref->top16);
                cos_sum += pm->cos_final;
                tau_sum += pm->margin;
            }
            printf("RawLogitAll | %2u | %5.1f%% | %5.1f%% |   %5.1f%%  |   %5.1f%%  |  %.4f   | %6.2f\n",
                   probes[p],
                   100.0 * top1_hits / n_samples, 100.0 * top5_hits / n_samples,
                   100.0 * t1_16_hits / n_samples, 100.0 * t16_rec / n_samples,
                   cos_sum / n_samples, tau_sum / n_samples);
        }
    }

    /* Confidence-Margin Early-Exit Gate Sweep on Held-Out Tokens */
    const float taus[10] = {0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 5.0f, 7.0f, 10.0f};
    printf("\n=== CONFIDENCE-MARGIN EARLY-EXIT GATE (eval=%u) ===\n", n_eval);
    for (int mode = 0; mode < 4; ++mode) {
        const char *mname = (mode == 0) ? "RawLogit" : (mode == 1) ? "Extrap(w=1)" : (mode == 2) ? "Extrap(w=2)" : "Extrap(w=4)";
        printf("--- %s ---\n", mname);
        printf("  tau  | Top1Agree%% | Top5Agree%% | AvgLayers | LayersSkipped%%\n");
        for (int ti = 0; ti < 10; ++ti) {
            float tau = taus[ti];
            double agree1 = 0, agree5 = 0, sum_L = 0;
            for (uint32_t s = 0; s < n_samples; ++s) {
                if (samples[s].is_cal) continue;
                const ProbeMetrics *ref = &all_metrics[s * n_vecs_per_tok + (n_probes - 1u)];
                uint32_t chosen_L = n_layers;
                const ProbeMetrics *chosen_pm = ref;
                for (uint32_t p = 0; p + 1 < n_probes; ++p) {
                    uint32_t idx = (mode == 0) ? p : (n_probes + p * n_win + (uint32_t)(mode - 1));
                    const ProbeMetrics *pm = &all_metrics[s * n_vecs_per_tok + idx];
                    if (pm->margin >= tau) {
                        chosen_L = probes[p];
                        chosen_pm = pm;
                        break;
                    }
                }
                if (chosen_pm->top1 == ref->top1) agree1 += 1.0;
                if (in_topk(ref->top1, chosen_pm->top16, 5)) agree5 += 1.0;
                sum_L += (double)chosen_L;
            }
            double avg_L = sum_L / n_eval;
            double skip_pct = 100.0 * ((double)n_layers - avg_L) / (double)n_layers;
            printf("%6.2f |   %6.2f%%  |   %6.2f%%  |   %5.2f   |    %6.2f%%\n",
                   tau, 100.0 * agree1 / n_eval, 100.0 * agree5 / n_eval, avg_L, skip_pct);
        }
    }

    /* Layer-wise SSD bytes analysis */
    uint64_t layer_bytes[128];
    uint64_t total_layer_bytes = 0, non_layer_bytes = 0;
    compute_layer_bytes(cart, n_layers, layer_bytes, &total_layer_bytes, &non_layer_bytes);
    uint64_t total_model_bytes = total_layer_bytes + non_layer_bytes;
    printf("\n=== LAYER WEIGHT BYTES BREAKDOWN ===\n");
    printf("total_layer_mb=%.2f non_layer_mb=%.2f total_model_mb=%.2f\n",
           (double)total_layer_bytes / (1024.0 * 1024.0),
           (double)non_layer_bytes / (1024.0 * 1024.0),
           (double)total_model_bytes / (1024.0 * 1024.0));
    for (uint32_t p = 0; p < n_probes; ++p) {
        uint32_t L = probes[p];
        uint64_t skipped = 0;
        for (uint32_t l = L; l < n_layers; ++l) skipped += layer_bytes[l];
        printf("Exit@L=%2u: skipped_layers=%2u/%2u (%.2f%%) skipped_weight_mb=%.2f (%.2f%% of model)\n",
               L, n_layers - L, n_layers, 100.0 * (double)(n_layers - L) / (double)n_layers,
               (double)skipped / (1024.0 * 1024.0),
               100.0 * (double)skipped / (double)total_model_bytes);
    }

    read_loadavg(load_after, sizeof(load_after));
    uint64_t ssd_bytes_fwd = pstats_after_fwd.ssd_bytes_read - pstats_before.ssd_bytes_read;
    printf("\nP2_SYS fwd_s=%.2f head_s=%.2f ssd_fwd_mb=%.2f vmhwm_mb=%.1f majflt=%ld cold_pagecache_pct=%.2f%% o_direct=%u load_before=\"%s\" load_after=\"%s\"\n",
           fwd_s, head_s, (double)ssd_bytes_fwd / (1024.0 * 1024.0),
           peak_rss_mb(), major_faults(), cold_pct, pstats_after_fwd.o_direct_active,
           load_before, load_after);

    free(probe_h);
    free(probe_logits);
    free(all_metrics);
    free(all_h);
    asi_planner_free(planner);
    return 0;
}
