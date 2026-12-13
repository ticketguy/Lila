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

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *kld_path = NULL;
    const char *csv_path = NULL;
    uint64_t ram_budget_mb = 5120;
    uint64_t pin_mb = 3200;
    uint32_t n_threads = 2;
    uint32_t batch_sz = 64;
    int use_sieve = 0;
    int sieve_k = 2048;
    int fp32_dot = 0;
    int32_t max_chunks = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--kld") == 0 && i + 1 < argc) kld_path = argv[++i];
        else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (strcmp(argv[i], "--pin-mb") == 0 && i + 1 < argc) pin_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch_sz = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--sieve") == 0 && i + 1 < argc) use_sieve = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sieve-k") == 0 && i + 1 < argc) sieve_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fp32-dot") == 0 && i + 1 < argc) fp32_dot = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-chunks") == 0 && i + 1 < argc) max_chunks = atoi(argv[++i]);
    }
    if (!model_path || !kld_path) {
        fprintf(stderr, "Usage: %s --model <m.asi> --kld <ref.kld> [--csv <out.csv>] [--pin-mb N] [--batch N] [--sieve 0|1] [--fp32-dot 0|1]\n", argv[0]);
        return 1;
    }
    if (fp32_dot) {
        setenv("ASI_PASS2_FP32_DOT", "1", 1);
    } else {
        unsetenv("ASI_PASS2_FP32_DOT");
    }

    FILE *kf = fopen(kld_path, "rb");
    if (!kf) { fprintf(stderr, "Cannot open KLD %s\n", kld_path); return 1; }
    char magic[9] = {0};
    if (fread(magic, 1, 8, kf) != 8 || strncmp(magic, "_logits_", 8) != 0) {
        fprintf(stderr, "Invalid KLD magic\n"); fclose(kf); return 1;
    }
    uint32_t n_ctx = 0;
    int32_t n_vocab = 0, n_chunk = 0;
    if (fread(&n_ctx, sizeof(n_ctx), 1, kf) != 1 ||
        fread(&n_vocab, sizeof(n_vocab), 1, kf) != 1 ||
        fread(&n_chunk, sizeof(n_chunk), 1, kf) != 1) {
        fprintf(stderr, "Invalid KLD header\n"); fclose(kf); return 1;
    }
    size_t n_tok_total = (size_t)n_chunk * (size_t)n_ctx;
    int32_t *tokens = (int32_t *)malloc(n_tok_total * sizeof(int32_t));
    if (!tokens || fread(tokens, sizeof(int32_t), n_tok_total, kf) != n_tok_total) {
        fprintf(stderr, "Failed reading KLD tokens\n"); fclose(kf); return 1;
    }

    char err[256] = {0};
    AsiPlanner *planner = asi_planner_create_pin(model_path, ram_budget_mb, pin_mb, n_ctx + 16u, batch_sz, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err); fclose(kf); free(tokens); return 1;
    }
    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    if ((int32_t)cart->config.vocab_size != n_vocab) {
        fprintf(stderr, "Vocab mismatch: asi=%u kld=%d\n", cart->config.vocab_size, n_vocab);
        asi_planner_free(planner); fclose(kf); free(tokens); return 1;
    }
    if (use_sieve) {
        if (asi_graph_vm_enable_sieve(vm, LILA_LHC_MODE_1BIT_1024, (uint32_t)sieve_k) != 0) {
            fprintf(stderr, "Warning: asi_graph_vm_enable_sieve failed (continuing without Sieve)\n");
        }
    }

    FILE *csvf = NULL;
    if (csv_path) {
        csvf = fopen(csv_path, "w");
        if (csvf) fprintf(csvf, "idx,chunk,pos,nll_base,nll_asi,kl_full,kl_cut16,top1,top5\n");
    }

    uint32_t first = n_ctx / 2u;
    size_t nv = 2u * (((size_t)n_vocab + 1u) / 2u) + 4u;
    uint16_t *qrow = (uint16_t *)malloc(nv * sizeof(uint16_t));
    float *asi_logits = (float *)malloc((size_t)batch_sz * (size_t)n_vocab * sizeof(float));
    float *base_logp = (float *)malloc((size_t)n_vocab * sizeof(float));
    if (!qrow || !asi_logits || !base_logp) return 1;

    double nll_asi = 0.0, nll_base = 0.0, kl_full_sum = 0.0, kl_cut16_sum = 0.0;
    uint64_t count = 0, top1_match = 0, top5_match = 0;
    double t0 = now_s();
    int32_t run_chunks = (max_chunks > 0 && max_chunks < n_chunk) ? max_chunks : n_chunk;

    for (int32_t c = 0; c < run_chunks; ++c) {
        asi_graph_vm_reset(vm);
        int32_t *ctoks = tokens + (size_t)c * (size_t)n_ctx;
        uint32_t pos = 0;
        while (pos < first) {
            uint32_t ch = first - pos;
            if (ch > batch_sz) ch = batch_sz;
            if (asi_graph_vm_forward_batch(vm, ctoks + pos, ch, pos, 0, NULL) != 0) {
                fprintf(stderr, "batch prefill failed at c=%d pos=%u\n", c, pos); return 1;
            }
            pos += ch;
        }
        while (pos < n_ctx - 1u) {
            uint32_t ch = (n_ctx - 1u) - pos;
            if (ch > batch_sz) ch = batch_sz;
            if (asi_graph_vm_forward_batch(vm, ctoks + pos, ch, pos, 0, asi_logits) != 0) {
                fprintf(stderr, "batch eval failed at c=%d pos=%u\n", c, pos); return 1;
            }
            for (uint32_t b = 0; b < ch; ++b) {
                if (fread(qrow, sizeof(uint16_t), nv, kf) != nv) {
                    fprintf(stderr, "Failed reading KLD row c=%d pos=%u b=%u\n", c, pos, b); return 1;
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

                /* Top-5 check: is base_top1 in ASI's top 5? */
                float base_top1_logit = al[base_top1];
                int greater_cnt = 0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    if (al[v] > base_top1_logit) {
                        greater_cnt++;
                        if (greater_cnt >= 5) break;
                    }
                }
                int t1 = (asi_top1 == base_top1) ? 1 : 0;
                int t5 = (greater_cnt < 5) ? 1 : 0;

                int32_t target = ctoks[pos + b + 1u];
                double na = -((double)al[target] - lse);
                double nb = -(double)base_logp[target];
                nll_asi += na;
                nll_base += nb;

                double kl_f = 0.0, kl_c = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    double lpb = (double)base_logp[v];
                    double pb = exp(lpb);
                    double lpa = (double)al[v] - lse;
                    double term = pb * (lpb - lpa);
                    kl_f += term;
                    if (base_logp[v] > -16.0f) kl_c += term;
                }
                kl_full_sum += kl_f;
                kl_cut16_sum += kl_c;
                top1_match += (uint64_t)t1;
                top5_match += (uint64_t)t5;
                if (csvf) {
                    fprintf(csvf, "%llu,%d,%u,%.6f,%.6f,%.6f,%.6f,%d,%d\n",
                            (unsigned long long)count, c, pos + b, nb, na, kl_f, kl_c, t1, t5);
                }
                count++;
            }
            pos += ch;
        }
        fprintf(stderr, "P2_PPL chunk %d/%d done (elapsed=%.1fs, ppl=%.4f, kl_cut16=%.6f)\n",
                c + 1, n_chunk, now_s() - t0, exp(nll_asi / (double)count), kl_cut16_sum / (double)count);
    }

    printf("P2_PPL n_chunks=%d n_ctx=%u scored=%llu elapsed_s=%.2f base_ppl=%.4f asi_ppl=%.4f kl_full=%.6f kl_cut16=%.6f top1=%.2f%% (%llu/%llu) top5=%.2f%% (%llu/%llu)\n",
           run_chunks, n_ctx, (unsigned long long)count, now_s() - t0,
           exp(nll_base / (double)count), exp(nll_asi / (double)count),
           kl_full_sum / (double)count, kl_cut16_sum / (double)count,
           100.0 * (double)top1_match / (double)count, (unsigned long long)top1_match, (unsigned long long)count,
           100.0 * (double)top5_match / (double)count, (unsigned long long)top5_match, (unsigned long long)count);

    if (csvf) fclose(csvf);
    free(qrow); free(asi_logits); free(base_logp); free(tokens);
    fclose(kf);
    asi_planner_free(planner);
    return 0;
}
