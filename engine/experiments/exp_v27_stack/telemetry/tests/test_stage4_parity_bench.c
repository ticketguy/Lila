#include "asi_telemetry.h"
#include "lila_asi.h"
#include "asi_platform.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEN_TOKENS 16
#define REPS 3

typedef struct {
    const char *name;
    AsiTelLevel level;
    uint64_t    mask;
    double      avg_decode_ms;
    double      tok_per_sec;
    double      overhead_pct;
    uint64_t    events_emitted;
    uint64_t    events_dropped;
    int32_t     tokens[GEN_TOKENS];
} BenchRow;

static void run_bench_level(LilaAsiModel *model,
                            const AsiV2ModelConfig *cfg,
                            const int32_t *prompt_ids,
                            int32_t n_prompt,
                            BenchRow *row)
{
    char err[256] = {0};
    LilaAsiSession *sess = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    assert(sess != NULL);

    AsiTelBus *bus = NULL;
    if (row->level != ASI_TEL_OFF) {
        bus = asi_tel_bus_create(16384u, row->level, row->mask);
        assert(bus != NULL);
        lila_asi_session_set_telemetry(sess, bus);
    }

    float *logits = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
    assert(logits != NULL);

    /* Warmup run */
    lila_asi_session_reset(sess);
    assert(lila_asi_eval_batch(sess, prompt_ids, (uint32_t)n_prompt, 0u, logits) == 0);
    uint64_t rng = 42ULL;
    for (int t = 0; t < 4; ++t) {
        int32_t tid = lila_asi_sample(logits, cfg->vocab_size, 0.0f, 1u, 1.0f, &rng);
        assert(lila_asi_eval_token(sess, tid, (uint32_t)n_prompt + (uint32_t)t, logits) == 0);
    }
    if (bus) {
        AsiTelEvent ev;
        while (asi_tel_poll(bus, &ev) == 1) {}
    }

    uint64_t total_decode_ns = 0ULL;
    for (int rep = 0; rep < REPS; ++rep) {
        lila_asi_session_reset(sess);
        assert(lila_asi_eval_batch(sess, prompt_ids, (uint32_t)n_prompt, 0u, logits) == 0);
        rng = 42ULL;
        uint64_t t0 = asi_monotonic_ns();
        for (int step = 0; step < GEN_TOKENS; ++step) {
            int32_t tid = lila_asi_sample(logits, cfg->vocab_size, 0.0f, 1u, 1.0f, &rng);
            if (rep == 0) row->tokens[step] = tid;
            else assert(row->tokens[step] == tid);
            if (step + 1 < GEN_TOKENS) {
                assert(lila_asi_eval_token(sess, tid, (uint32_t)n_prompt + (uint32_t)step, logits) == 0);
            }
        }
        total_decode_ns += (asi_monotonic_ns() - t0);
        if (bus) {
            AsiTelEvent ev;
            while (asi_tel_poll(bus, &ev) == 1) {}
        }
    }

    double total_steps = (double)(REPS * (GEN_TOKENS - 1));
    row->avg_decode_ms = ((double)total_decode_ns * 1e-6) / total_steps;
    row->tok_per_sec = 1000.0 / row->avg_decode_ms;

    free(logits);
    lila_asi_session_free(sess);
    if (bus) {
        AsiTelBusStats st;
        asi_tel_stats(bus, &st);
        row->events_emitted = st.emitted;
        row->events_dropped = st.dropped;
        asi_tel_bus_destroy(bus);
    }
}

int main(int argc, char **argv)
{
    const char *model_path = (argc > 1) ? argv[1] : "../models/qwen35_08b_v27_vm.asi";
    setenv("LILA_ASI_MODE", "fast", 1);
    setenv("LILA_ASI_SPECULATIVE", "0", 1);

    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    assert(model != NULL);
    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(model, &cfg) == 0);
    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    assert(tok != NULL);

    const char *prompt = "Explain the architecture of a modern CPU cache in one short paragraph.";
    int32_t p_ids[64];
    int32_t np = lila_asi_tok_encode(tok, prompt, strlen(prompt), LILA_ASI_TOK_ENCODE_RAW, p_ids, 64);
    assert(np > 0);

    BenchRow rows[4] = {
        { "OFF",        ASI_TEL_OFF,        ASI_TEL_MASK_NONE,       0, 0, 0, 0, 0, {0} },
        { "LIGHT",      ASI_TEL_LIGHT,      ASI_TEL_MASK_LIGHT,      0, 0, 0, 0, 0, {0} },
        { "DETAILED",   ASI_TEL_DETAILED,   ASI_TEL_MASK_DETAILED,   0, 0, 0, 0, 0, {0} },
        { "DIAGNOSTIC", ASI_TEL_DIAGNOSTIC, ASI_TEL_MASK_DIAGNOSTIC, 0, 0, 0, 0, 0, {0} },
    };

    for (int i = 0; i < 4; ++i) {
        run_bench_level(model, &cfg, p_ids, np, &rows[i]);
    }

    /* Verify 100% greedy token parity across all 4 levels */
    for (int i = 1; i < 4; ++i) {
        for (int t = 0; t < GEN_TOKENS; ++t) {
            if (rows[i].tokens[t] != rows[0].tokens[t]) {
                fprintf(stderr, "PARITY MISMATCH at level=%s step=%d: %d != %d\n",
                        rows[i].name, t, rows[i].tokens[t], rows[0].tokens[t]);
                return 1;
            }
        }
        rows[i].overhead_pct = ((rows[i].avg_decode_ms - rows[0].avg_decode_ms) / rows[0].avg_decode_ms) * 100.0;
    }

    printf("=== Stage 4 Greedy Parity & Instrumentation Overhead Report ===\n");
    printf("Model: %s | Prompt tokens=%d | Decode steps=%d x %d reps | Parity: 100%% BIT-IDENTICAL\n",
           model_path, np, GEN_TOKENS - 1, REPS);
    printf("%-12s | %10s | %10s | %10s | %10s | %8s\n",
           "Level", "ms/tok", "tok/s", "Overhead%", "Emitted", "Dropped");
    printf("-------------|------------|------------|------------|------------|---------\n");
    for (int i = 0; i < 4; ++i) {
        printf("%-12s | %10.3f | %10.2f | %9.2f%% | %10llu | %8llu\n",
               rows[i].name, rows[i].avg_decode_ms, rows[i].tok_per_sec,
               rows[i].overhead_pct,
               (unsigned long long)rows[i].events_emitted,
               (unsigned long long)rows[i].events_dropped);
    }

    lila_asi_tok_free(tok);
    lila_asi_close(model);
    printf("\nSTAGE 4 PARITY & BENCHMARK PASSED.\n");
    return 0;
}
