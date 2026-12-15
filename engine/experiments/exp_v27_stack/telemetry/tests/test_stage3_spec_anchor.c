#include "asi_telemetry.h"
#include "lila_asi.h"
#include "asi_state_centric.h"
#include "asi_planner.h"
#include "asi_graph_vm.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *m08 = (argc > 1) ? argv[1] : "../models/qwen35_08b_v27_vm.asi";
    const char *m27 = "../models/qwen38_27b_v27_r4.asi";

    printf("=== Stage 3 Test 1: Die-Bing Speculation + Anchor Fork/Restore/Commit/Abandon ===\n");
    setenv("LILA_ASI_MODE", "fast", 1);
    setenv("LILA_ASI_SPECULATIVE", "1", 1);
    setenv("LILA_ASI_SPEC_DRAFT_LEN", "2", 1);

    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(m08, err, sizeof(err));
    assert(model != NULL);
    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(model, &cfg) == 0);

    LilaAsiSession *sess = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    assert(sess != NULL);

    AsiTelBus *bus = asi_tel_bus_create(8192, ASI_TEL_DETAILED, ASI_TEL_MASK_DETAILED);
    assert(bus != NULL);
    lila_asi_session_set_telemetry(sess, bus);

    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    assert(tok != NULL);

    /* Prompt with repeated pattern to trigger Die-Bing n-gram draft & verify */
    const char *prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma";
    int32_t ids[64];
    int32_t np = lila_asi_tok_encode(tok, prompt, strlen(prompt), LILA_ASI_TOK_ENCODE_RAW, ids, 64);
    assert(np > 0);

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    assert(logits != NULL);
    assert(lila_asi_eval_batch(sess, ids, (uint32_t)np, 0u, logits) == 0);

    /* Anchor fork at prompt boundary */
    uint32_t cp1 = 0u;
    assert(lila_asi_cp_fork(sess, (uint32_t)np, 42ULL, "prompt_root", &cp1) == 0);
    assert(cp1 != ASI_CP_INVALID);

    uint64_t rng = 42ULL;
    uint32_t pos = (uint32_t)np;
    for (int i = 0; i < 8; ++i) {
        int32_t next_id = lila_asi_sample(logits, cfg.vocab_size, 0.0f, 1u, 1.0f, &rng);
        assert(lila_asi_eval_token(sess, next_id, pos++, logits) == 0);
    }

    /* Fork branch 2, then restore cp1, then commit cp1 & abandon cp2 */
    uint32_t cp2 = 0u;
    assert(lila_asi_cp_fork(sess, pos, rng, "branch_2", &cp2) == 0);
    uint32_t rest_n = 0u;
    uint64_t rest_rng = 0ULL;
    assert(lila_asi_cp_restore(sess, cp1, &rest_n, &rest_rng) == 0);
    assert(rest_n == (uint32_t)np);
    assert(lila_asi_cp_commit(sess, cp1) == 0);
    assert(lila_asi_cp_abandon(sess, cp2) == 0);

    AsiTelEvent ev;
    int db_events = 0, db_verify = 0, anchor_events = 0;
    while (asi_tel_poll(bus, &ev) == 1) {
        if (ev.event_type == ASI_TEL_EVT_DIEBING_STEP) {
            db_events++;
            if (ev.data.diebing.kind == ASI_TEL_DB_VERIFY_BATCH) db_verify++;
        } else if (ev.event_type == ASI_TEL_EVT_ANCHOR_OP) {
            anchor_events++;
        }
    }
    printf("Die-Bing events=%d (verify_batches=%d), Anchor events=%d\n",
           db_events, db_verify, anchor_events);
    assert(db_events >= 1);
    assert(anchor_events == 5); /* fork cp1, fork cp2, restore cp1, commit cp1, abandon cp2 */

    free(logits);
    lila_asi_tok_free(tok);
    lila_asi_session_free(sess);
    lila_asi_close(model);

    printf("\n=== Stage 3 Test 2: Storage / Planner Telemetry (0.8B VM + 27B Planner Probe) ===\n");
    AsiPlanner *p08 = asi_planner_create(m08, 0, 256, 0, 2, err, sizeof(err));
    assert(p08 != NULL);
    asi_planner_set_telemetry(p08, bus, 2u);
    AsiGraphVM *vm08 = asi_planner_vm(p08);
    assert(vm08 != NULL);
    float *vm_logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    assert(vm_logits != NULL);
    assert(asi_graph_vm_forward_token(vm08, ids[0], 0u, vm_logits) == 0);
    free(vm_logits);

    int stor_08 = 0, vm_nodes = 0;
    while (asi_tel_poll(bus, &ev) == 1) {
        if (ev.event_type == ASI_TEL_EVT_STORAGE_EVENT) stor_08++;
        if (ev.event_type == ASI_TEL_EVT_LAYER_EXEC &&
            ev.data.layer.layer_kind == ASI_TEL_LAYER_VM_GRAPH) vm_nodes++;
    }
    printf("0.8B Planner storage events=%d, VM graph node events=%d\n", stor_08, vm_nodes);
    assert(stor_08 >= 1);
    assert(vm_nodes > 0);
    asi_planner_free(p08);

    /* Quick 27B Larger-Than-RAM planner init + mincore probe (if 27B file present) */
    FILE *f27 = fopen(m27, "rb");
    if (f27) {
        fclose(f27);
        AsiPlanner *p27 = asi_planner_create(m27, 1536, 128, 0, 2, err, sizeof(err));
        if (p27) {
            asi_planner_set_telemetry(p27, bus, 3u);
            double cold_pct = asi_planner_measure_cold_pagecache(p27);
            AsiPlannerStats ps;
            asi_planner_get_stats(p27, &ps);
            printf("27B Planner: mode=%d quartz=%.1f MiB wafer=%.1f MiB o_direct=%u cold_pct=%.2f%%\n",
                   (int)ps.mode,
                   (double)ps.quartz_pinned_bytes / (1024.0 * 1024.0),
                   (double)ps.wafer_ring_bytes / (1024.0 * 1024.0),
                   ps.o_direct_active, cold_pct);
            int stor_27 = 0;
            while (asi_tel_poll(bus, &ev) == 1) {
                if (ev.event_type == ASI_TEL_EVT_STORAGE_EVENT) stor_27++;
            }
            assert(stor_27 >= 2); /* PLANNER_INIT + MINCORE_PROBE */
            asi_planner_free(p27);
        }
    }

    asi_tel_bus_destroy(bus);
    printf("\nSTAGE 3 VERIFICATION PASSED.\n");
    return 0;
}
