#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

int main(int argc, char **argv)
{
    const char *model_path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    const char *kld_path = "/tmp/q8_27b_512.kld";
    uint64_t ram_budget_mb = 5120;
    uint64_t pin_mb = 3200;
    uint32_t n_threads = 2;
    uint32_t batch_sz = 16;
    int add_bos = 0;
    int32_t bos_id = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--kld") == 0 && i + 1 < argc) kld_path = argv[++i];
        else if (strcmp(argv[i], "--pin-mb") == 0 && i + 1 < argc) pin_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_sz = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--bos-id") == 0 && i + 1 < argc) { bos_id = atoi(argv[++i]); add_bos = 1; }
    }

    FILE *kf = fopen(kld_path, "rb");
    if (!kf) {
        fprintf(stderr, "Cannot open KLD %s\n", kld_path);
        return 1;
    }
    char magic[9] = {0};
    if (fread(magic, 1, 8, kf) != 8 || strncmp(magic, "_logits_", 8) != 0) {
        fprintf(stderr, "Invalid KLD magic\n");
        fclose(kf);
        return 1;
    }
    uint32_t n_ctx = 0;
    int32_t n_vocab = 0, n_chunk = 0;
    if (fread(&n_ctx, sizeof(n_ctx), 1, kf) != 1 ||
        fread(&n_vocab, sizeof(n_vocab), 1, kf) != 1 ||
        fread(&n_chunk, sizeof(n_chunk), 1, kf) != 1) {
        fprintf(stderr, "Invalid KLD header\n");
        fclose(kf);
        return 1;
    }
    size_t n_tok_total = (size_t)n_chunk * (size_t)n_ctx;
    int32_t *tokens = (int32_t *)malloc(n_tok_total * sizeof(int32_t));
    if (!tokens || fread(tokens, sizeof(int32_t), n_tok_total, kf) != n_tok_total) {
        fprintf(stderr, "Failed reading KLD tokens\n");
        fclose(kf);
        return 1;
    }

    char err[256] = {0};
    AsiPlanner *planner = asi_planner_create_pin(model_path, ram_budget_mb, pin_mb, n_ctx + 16u, batch_sz, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err);
        fclose(kf);
        free(tokens);
        return 1;
    }
    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    if ((int32_t)cart->config.vocab_size != n_vocab) {
        fprintf(stderr, "Vocab mismatch: asi=%u kld=%d\n", cart->config.vocab_size, n_vocab);
        asi_planner_free(planner);
        fclose(kf);
        free(tokens);
        return 1;
    }

    /* Exact full-vocab logits (Sieve OFF) */
    uint32_t first = n_ctx / 2u;
    size_t nv = 2u * (((size_t)n_vocab + 1u) / 2u) + 4u;
    uint16_t *qrow = (uint16_t *)malloc(nv * sizeof(uint16_t));
    float *asi_logits = (float *)malloc((size_t)batch_sz * (size_t)n_vocab * sizeof(float));
    float *base_logp = (float *)malloc((size_t)n_vocab * sizeof(float));
    if (!qrow || !asi_logits || !base_logp) return 1;

    double nll_asi = 0.0, nll_base = 0.0, kl_sum = 0.0;
    uint64_t count = 0, top1_match = 0;
    double t0 = now_s();

    for (int32_t c = 0; c < n_chunk; ++c) {
        asi_graph_vm_reset(vm);
        int32_t *ctoks = tokens + (size_t)c * (size_t)n_ctx;
        int32_t saved0 = ctoks[0];
        if (add_bos && bos_id >= 0) ctoks[0] = bos_id;

        /* Prefill 0 .. first - 1 without storing logits, then first .. n_ctx - 2 with causal batch_mode=0 */
        uint32_t pos = 0;
        while (pos < first) {
            uint32_t ch = first - pos;
            if (ch > batch_sz) ch = batch_sz;
            if (asi_graph_vm_forward_batch(vm, ctoks + pos, ch, pos, 0, NULL) != 0) {
                fprintf(stderr, "batch prefill failed at c=%d pos=%u\n", c, pos);
                return 1;
            }
            pos += ch;
        }
        while (pos < n_ctx - 1u) {
            uint32_t ch = (n_ctx - 1u) - pos;
            if (ch > batch_sz) ch = batch_sz;
            if (asi_graph_vm_forward_batch(vm, ctoks + pos, ch, pos, 0, asi_logits) != 0) {
                fprintf(stderr, "batch eval failed at c=%d pos=%u\n", c, pos);
                return 1;
            }
            for (uint32_t b = 0; b < ch; ++b) {
                if (fread(qrow, sizeof(uint16_t), nv, kf) != nv) {
                    fprintf(stderr, "Failed reading KLD row c=%d pos=%u b=%u\n", c, pos, b);
                    return 1;
                }
                float scale = 0.0f, min_lp = 0.0f;
                memcpy(&scale, qrow, sizeof(float));
                memcpy(&min_lp, qrow + 2, sizeof(float));
                const uint16_t *qp = qrow + 4;
                int32_t base_top1 = 0;
                float base_max_lp = -1e30f;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    float lp = min_lp + scale * (float)qp[v];
                    base_logp[v] = lp;
                    if (lp > base_max_lp) { base_max_lp = lp; base_top1 = v; }
                }

                const float *al = asi_logits + (size_t)b * (size_t)n_vocab;
                float max_a = al[0];
                int32_t asi_top1 = 0;
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (al[v] > max_a) { max_a = al[v]; asi_top1 = v; }
                }
                double sum_exp = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) sum_exp += exp((double)al[v] - (double)max_a);
                double lse = (double)max_a + log(sum_exp);

                int32_t target = ctoks[pos + b + 1u];
                double lp_asi_target = (double)al[target] - lse;
                nll_asi += -lp_asi_target;
                nll_base += -(double)base_logp[target];

                double kl = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    double pb = exp((double)base_logp[v]);
                    double lpa = (double)al[v] - lse;
                    kl += pb * ((double)base_logp[v] - lpa);
                }
                kl_sum += kl;
                if (asi_top1 == base_top1) top1_match++;
                count++;
            }
            pos += ch;
        }
        ctoks[0] = saved0;
        fprintf(stderr, "ASI_PPL chunk %d/%d done (elapsed=%.1fs, running_ppl=%.4f, running_kl=%.6f)\n",
                c + 1, n_chunk, now_s() - t0, exp(nll_asi / (double)count), kl_sum / (double)count);
    }

    printf("ASI_27B_PPL n_chunks=%d n_ctx=%u scored=%llu elapsed_s=%.2f base_ppl=%.4f asi_ppl=%.4f mean_kl=%.6f top1_match=%.2f%% (%llu/%llu)\n",
           n_chunk, n_ctx, (unsigned long long)count, now_s() - t0,
           exp(nll_base / (double)count), exp(nll_asi / (double)count),
           kl_sum / (double)count, 100.0 * (double)top1_match / (double)count,
           (unsigned long long)top1_match, (unsigned long long)count);

    free(qrow); free(asi_logits); free(base_logp); free(tokens);
    fclose(kf);
    asi_planner_free(planner);
    return 0;
}
