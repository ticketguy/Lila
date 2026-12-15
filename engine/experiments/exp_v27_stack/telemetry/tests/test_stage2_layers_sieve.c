#include "asi_telemetry.h"
#include "lila_asi.h"
#include "asi_state_centric.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *model_path = (argc > 1) ? argv[1]
        : "../models/qwen35_08b_v27_vm.asi";

    printf("=== Stage 2: Tensor Inspection, Kernels, Per-Layer, Math & Sieve ===\n");
    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    assert(model != NULL);

    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(model, &cfg) == 0);

    uint32_t total_tensors = 0;
    assert(lila_asi_model_inspect_tensors(model, NULL, 0u, &total_tensors) == 0);
    printf("Model tensors: %u (n_layers=%u, H=%u, I=%u, V=%u)\n",
           total_tensors, cfg.n_layers, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size);
    assert(total_tensors > 200u);

    AsiTelTensorInfo *tinfos = (AsiTelTensorInfo *)calloc(total_tensors, sizeof(AsiTelTensorInfo));
    assert(tinfos != NULL);
    int n_got = lila_asi_model_inspect_tensors(model, tinfos, total_tensors, &total_tensors);
    assert(n_got == (int)total_tensors);
    assert(tinfos[0].name[0] != '\0' && tinfos[0].data_size > 0ULL);
    printf("Sample tensor[0]: %s quant=%u shape=[%llu,%llu] bytes=%llu\n",
           tinfos[0].name, tinfos[0].quant_type,
           (unsigned long long)tinfos[0].shape[0],
           (unsigned long long)tinfos[0].shape[1],
           (unsigned long long)tinfos[0].data_size);
    free(tinfos);

    /* Ensure speculative OFF for direct single-token layer decode path, and Sieve ON */
    setenv("LILA_ASI_SPECULATIVE", "0", 1);
    setenv("LILA_ASI_MODE", "fast", 1);

    LilaAsiSession *sess = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    assert(sess != NULL);

    AsiTelKernelInfo ki;
    assert(lila_asi_session_inspect_kernels(sess, &ki) == 0);
    printf("Kernels: arch=%s lmhead=%s K=%u avx2=%u blis=%u chunkwy=%u q6k_dot2=%u\n",
           ki.arch_name, ki.lmhead_mode, ki.lmhead_k, ki.avx2_fma_f16c,
           ki.blis_prefill, ki.chunkwy_enabled, ki.q6k_dot2);
    assert(ki.n_threads == 2u);

    AsiTelBus *bus = asi_tel_bus_create(8192, ASI_TEL_DETAILED, ASI_TEL_MASK_DETAILED);
    assert(bus != NULL);
    lila_asi_session_set_telemetry(sess, bus);

    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    assert(tok != NULL);
    int32_t ids[32];
    const char *prompt = "The capital of France is";
    int32_t np = lila_asi_tok_encode(tok, prompt, strlen(prompt), LILA_ASI_TOK_ENCODE_RAW, ids, 32);
    assert(np > 0);

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    assert(logits != NULL);
    assert(lila_asi_eval_batch(sess, ids, (uint32_t)np, 0u, logits) == 0);

    /* Drain prefill events */
    AsiTelEvent ev;
    int prefill_layers = 0;
    while (asi_tel_poll(bus, &ev) == 1) {
        if (ev.event_type == ASI_TEL_EVT_LAYER_EXEC) prefill_layers++;
    }
    printf("Prefill LAYER_EXEC events: %d (expected %u)\n", prefill_layers, cfg.n_layers);
    assert(prefill_layers == (int)cfg.n_layers);

    /* Run 1 token in DETAILED mode */
    uint64_t rng = 1ULL;
    int32_t tok0 = lila_asi_sample(logits, cfg.vocab_size, 0.0f, 1u, 1.0f, &rng);
    assert(lila_asi_eval_token(sess, tok0, (uint32_t)np, logits) == 0);

    int det_layers = 0, det_dn = 0, det_fa = 0, det_sieve = 0;
    int layer_seen[64] = {0};
    while (asi_tel_poll(bus, &ev) == 1) {
        if (ev.event_type == ASI_TEL_EVT_LAYER_EXEC) {
            assert(ev.dur_ns > 0ULL);
            assert(ev.layer_idx >= 0 && ev.layer_idx < (int32_t)cfg.n_layers);
            layer_seen[ev.layer_idx] = 1;
            det_layers++;
            if (ev.data.layer.layer_kind == ASI_TEL_LAYER_DELTANET) det_dn++;
            else det_fa++;
            assert(ev.data.layer.weight_bytes > 0ULL);
            assert(ev.data.layer.est_flops > 0ULL);
        } else if (ev.event_type == ASI_TEL_EVT_SIEVE_STEP) {
            det_sieve++;
            printf("SIEVE_STEP: mode=%u top_k=%u cands=%u s1=%.3f ms s2=%.3f ms coarse=%llu B fine=%llu B\n",
                   ev.data.sieve.mode, ev.data.sieve.top_k, ev.data.sieve.candidates_eval,
                   (double)ev.data.sieve.stage1_ns * 1e-6, (double)ev.data.sieve.stage2_ns * 1e-6,
                   (unsigned long long)ev.data.sieve.coarse_bytes,
                   (unsigned long long)ev.data.sieve.fine_bytes);
            assert(ev.data.sieve.candidates_eval > 0u);
            assert(ev.data.sieve.stage1_ns > 0ULL);
            assert(ev.data.sieve.stage2_ns > 0ULL);
        }
    }
    printf("Decode DETAILED: layers=%d (dn=%d fa=%d) sieve=%d\n", det_layers, det_dn, det_fa, det_sieve);
    assert(det_layers == (int)cfg.n_layers);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) assert(layer_seen[l] == 1);
    assert(det_sieve == 1);

    /* Switch to DIAGNOSTIC mode and run 1 token -> verify OP_MATH tensor stats */
    asi_tel_bus_configure(bus, ASI_TEL_DIAGNOSTIC, ASI_TEL_MASK_DIAGNOSTIC);
    int32_t tok1 = lila_asi_sample(logits, cfg.vocab_size, 0.0f, 1u, 1.0f, &rng);
    assert(lila_asi_eval_token(sess, tok1, (uint32_t)np + 1u, logits) == 0);

    int math_events = 0;
    while (asi_tel_poll(bus, &ev) == 1) {
        if (ev.event_type == ASI_TEL_EVT_OP_MATH) {
            math_events++;
            assert(isfinite(ev.data.math.l2_norm) && ev.data.math.l2_norm > 0.0);
            assert(isfinite(ev.data.math.rms) && ev.data.math.rms > 0.0);
            assert(ev.data.math.nan_inf_count == 0u);
            assert(ev.data.math.total_elems == cfg.hidden_size);
        }
    }
    /* Expected: embed_out + 2*n_layers + final_norm_out */
    int expected_math = 2 + 2 * (int)cfg.n_layers;
    printf("Decode DIAGNOSTIC: OP_MATH events=%d (expected %d)\n", math_events, expected_math);
    assert(math_events == expected_math);

    AsiTelBusStats st;
    asi_tel_stats(bus, &st);
    assert(st.dropped == 0ULL);

    free(logits);
    lila_asi_tok_free(tok);
    lila_asi_session_free(sess);
    asi_tel_bus_destroy(bus);
    lila_asi_close(model);
    printf("\nSTAGE 2 VERIFICATION PASSED.\n");
    return 0;
}
