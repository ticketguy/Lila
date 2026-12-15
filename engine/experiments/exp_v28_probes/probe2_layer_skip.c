#include "lila_asi.h"
#include "asi_v2.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void asi_probe2_set_skip_mask(uint64_t mask);

static int argmax_f32(const float *v, uint32_t n) {
    int best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; best = (int)i; }
    }
    return best;
}

static int in_top5(const float *v, uint32_t n, int target) {
    float tv = v[target];
    int greater = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (v[i] > tv) {
            greater++;
            if (greater >= 5) return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.asi> [n_steps=128]\n", argv[0]);
        return 2;
    }
    const char *mpath = argv[1];
    int n_steps = (argc >= 3) ? atoi(argv[2]) : 128;

    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(mpath, err, sizeof(err));
    if (!model) { fprintf(stderr, "open err: %s\n", err); return 1; }
    AsiV2ModelConfig cfg;
    lila_asi_model_info(model, &cfg);
    uint32_t V = cfg.vocab_size;
    float *logits = (float *)malloc((size_t)V * sizeof(float));

    const int32_t prompt[8] = {7734, 264, 2716, 10597, 11782, 24228, 1204, 6235};
    int32_t *gt_toks = (int32_t *)malloc((size_t)(8 + n_steps) * sizeof(int32_t));
    memcpy(gt_toks, prompt, sizeof(prompt));

    /* 1. Generate Ground Truth sequence with full 24/24 layers */
    asi_probe2_set_skip_mask(0ULL);
    LilaAsiSession *s_gt = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    if (!s_gt) { fprintf(stderr, "sess err: %s\n", err); return 1; }
    for (int i = 0; i < 8; ++i) lila_asi_eval_token(s_gt, gt_toks[i], (uint32_t)i, logits);
    for (int t = 0; t < n_steps; ++t) {
        int32_t nxt = argmax_f32(logits, V);
        gt_toks[8 + t] = nxt;
        if (t + 1 < n_steps) lila_asi_eval_token(s_gt, nxt, (uint32_t)(8 + t), logits);
    }
    lila_asi_session_free(s_gt);

    struct { const char *name; uint64_t keep_mask; int kept; } cfgs[] = {
        {"full_24_sanity",       0xFFFFFFULL, 24},
        {"bookend_strided_12",   (1ULL<<0)|(1ULL<<1)|(1ULL<<2)|(1ULL<<3)|(1ULL<<6)|(1ULL<<8)|(1ULL<<10)|(1ULL<<12)|(1ULL<<14)|(1ULL<<16)|(1ULL<<22)|(1ULL<<23), 12},
        {"bookend_strided_8",    (1ULL<<0)|(1ULL<<1)|(1ULL<<6)|(1ULL<<12)|(1ULL<<18)|(1ULL<<21)|(1ULL<<22)|(1ULL<<23), 8},
        {"bookend_only_6",       (1ULL<<0)|(1ULL<<1)|(1ULL<<2)|(1ULL<<21)|(1ULL<<22)|(1ULL<<23), 6},
        {"bookend_plus_fullattn_10", (1ULL<<0)|(1ULL<<1)|(1ULL<<3)|(1ULL<<7)|(1ULL<<11)|(1ULL<<15)|(1ULL<<19)|(1ULL<<21)|(1ULL<<22)|(1ULL<<23), 10},
    };

    printf("{\n  \"model\": \"%s\",\n  \"n_layers\": %u,\n  \"n_steps\": %d,\n  \"configs\": [\n",
           mpath, cfg.n_layers, n_steps);
    int n_cfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
    for (int ci = 0; ci < n_cfgs; ++ci) {
        uint64_t skip_mask = (~cfgs[ci].keep_mask) & ((1ULL << cfg.n_layers) - 1ULL);
        asi_probe2_set_skip_mask(skip_mask);
        LilaAsiSession *s = lila_asi_session_create(model, 512, 2, err, sizeof(err));
        int top1 = 0, top5 = 0;
        for (int i = 0; i < 8; ++i) lila_asi_eval_token(s, gt_toks[i], (uint32_t)i, logits);
        for (int t = 0; t < n_steps; ++t) {
            int32_t target = gt_toks[8 + t];
            if (argmax_f32(logits, V) == target) top1++;
            if (in_top5(logits, V, target)) top5++;
            if (t + 1 < n_steps) lila_asi_eval_token(s, target, (uint32_t)(8 + t), logits);
        }
        lila_asi_session_free(s);
        double alpha = (double)top1 / (double)n_steps;
        double e_gamma4 = (alpha < 0.9999) ? ((1.0 - pow(alpha, 5.0)) / (1.0 - alpha)) : 5.0;
        printf("    {\"name\": \"%s\", \"kept_layers\": %d, \"top1\": %d, \"top5\": %d, \"alpha\": %.4f, \"top5_rate\": %.4f, \"expected_tok_per_sweep_g4\": %.3f}%s\n",
               cfgs[ci].name, cfgs[ci].kept, top1, top5, alpha, (double)top5 / (double)n_steps,
               e_gamma4, (ci + 1 < n_cfgs) ? "," : "");
    }
    printf("  ]\n}\n");

    free(gt_toks);
    free(logits);
    lila_asi_close(model);
    return 0;
}
