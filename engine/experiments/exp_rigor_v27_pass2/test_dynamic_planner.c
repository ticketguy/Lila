#include "asi_planner.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *model_path = (argc > 1) ? argv[1] : "/tmp/p2_08b_patha_q4km.asi";
    char err[256] = {0};
    AsiPlanner *p = asi_planner_create_adaptive_ex(
        model_path, 0, ASI_PIN_AUTO, UINT64_MAX, 512u, 1u, 2u, 0, 1, 8u, err, sizeof(err));
    if (!p) {
        fprintf(stderr, "planner init failed: %s\n", err);
        return 1;
    }

    AsiPlannerStats st0;
    asi_planner_get_stats(p, &st0);
    const AsiV2Cartridge *cart = asi_planner_cartridge(p);
    assert(cart != NULL);
    assert(st0.n_tensors_pinned > 0);
    assert(st0.n_tensors_cold > 0);

    /* Find a cold pinnable tensor (> 512 KiB) and give it 100 hits while keeping pinned tensors at 1 */
    int target_cold = -1;
    for (uint32_t i = 0; i < cart->n_tensors; ++i) {
        asi_planner_test_inject_hits(p, i, 1ULL);
    }
    /* Prefer a cold tensor <= 4 MiB so it fits inside a pinned >512 KiB tensor */
    for (uint32_t i = cart->n_tensors; i > 0; --i) {
        uint32_t idx = i - 1u;
        const AsiV2TensorEntry *t = &cart->tensors[idx];
        if (strcmp(t->name, "token_embd.weight") == 0 || strcmp(t->name, "output.weight") == 0) continue;
        if (t->data_size > 512ULL * 1024ULL && t->data_size <= 4ULL * 1024ULL * 1024ULL) {
            target_cold = (int)idx;
            break;
        }
    }
    assert(target_cold >= 0);
    asi_planner_test_inject_hits(p, (uint32_t)target_cold, 100ULL);

    int swapped = asi_planner_rebalance_hot_slots(p);
    AsiPlannerStats st1;
    asi_planner_get_stats(p, &st1);
    printf("HOT_SWAP_TEST swapped=%d pinned_before=%llu pinned_after=%llu budget=%llu\n",
           swapped,
           (unsigned long long)st0.quartz_pinned_bytes,
           (unsigned long long)st1.quartz_pinned_bytes,
           (unsigned long long)st1.pin_budget_bytes);
    assert(swapped == 1);
    assert(st1.quartz_pinned_bytes <= st1.pin_budget_bytes);

    asi_planner_free(p);
    printf("TEST_DYNAMIC_PLANNER_PASS\n");
    return 0;
}
