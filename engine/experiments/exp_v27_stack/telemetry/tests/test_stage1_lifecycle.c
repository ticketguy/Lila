#include "asi_telemetry.h"
#include "lila_asi.h"
#include "asi_state_centric.h"
#include "asi_platform.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void drain_and_verify(AsiTelBus *bus, int *out_counts, int verbose)
{
    AsiTelEvent ev;
    uint64_t prev_seq = 0;
    char json[4096];
    while (asi_tel_poll(bus, &ev) == 1) {
        assert(ev.seq > prev_seq);
        prev_seq = ev.seq;
        if (ev.event_type < 32u) out_counts[ev.event_type]++;
        int n = asi_tel_event_to_ndjson(&ev, json, sizeof(json));
        assert(n > 0 && (size_t)n < sizeof(json));
        assert(json[0] == '{' && json[n - 1] == '\n');
        if (verbose) fputs(json, stdout);
    }
}

int main(int argc, char **argv)
{
    const char *model_path = (argc > 1) ? argv[1]
        : "../models/qwen35_08b_v27_vm.asi";

    printf("=== Stage 1 Test 1: Bounded Ring Drop Accounting ===\n");
    AsiTelBus *small = asi_tel_bus_create(256, ASI_TEL_LIGHT, ASI_TEL_MASK_LIGHT);
    assert(small != NULL);
    for (int i = 0; i < 5000; ++i) {
        AsiTelEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.event_type = ASI_TEL_EVT_DIAG_NOTICE;
        ev.category = ASI_TEL_CAT_DIAG;
        ev.level = ASI_TEL_LIGHT;
        ev.provenance = ASI_SIG_MEASURED;
        ev.data.diag.code = (uint32_t)i;
        snprintf(ev.data.diag.signal_name, sizeof(ev.data.diag.signal_name), "ring_test");
        snprintf(ev.data.diag.message, sizeof(ev.data.diag.message), "msg_%d", i);
        asi_tel_emit(small, &ev);
    }
    AsiTelBusStats st;
    asi_tel_stats(small, &st);
    printf("Ring stats before drain: cap=%u occ=%u emitted=%llu dropped=%llu\n",
           st.ring_capacity, st.ring_occupancy,
           (unsigned long long)st.emitted, (unsigned long long)st.dropped);
    assert(st.ring_capacity == 256u);
    assert(st.ring_occupancy == 256u);
    assert(st.emitted == 5000ULL);
    assert(st.dropped == 4744ULL);

    int dummy_counts[32] = {0};
    drain_and_verify(small, dummy_counts, 0);
    asi_tel_stats(small, &st);
    assert(st.delivered == 256ULL);
    assert(dummy_counts[ASI_TEL_EVT_DIAG_NOTICE] == 256);
    asi_tel_bus_destroy(small);

    printf("\n=== Stage 1 Test 2: Capabilities & OS Memory Probe ===\n");
    AsiTelCapabilities caps;
    assert(asi_tel_query_capabilities(&caps) == 0);
    printf("CPUs=%u MemTotal=%.2f GiB MemAvail=%.2f GiB ISA=%s\n",
           caps.n_cpus_online,
           (double)caps.host_mem_total_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)caps.host_mem_avail_bytes / (1024.0 * 1024.0 * 1024.0),
           caps.cpu_features);
    printf("HW PMU available=%u reason=%s\n", caps.hw_pmu_available, caps.hw_pmu_reason);
    assert(caps.abi_version == ASI_TELEMETRY_ABI_VERSION);
    assert(caps.n_cpus_online >= 1u);
    assert(caps.host_mem_total_bytes > 0ULL);

    printf("\n=== Stage 1 Test 3: Real Inference Lifecycle + Tokenize + Prefill/Decode + Memory ===\n");
    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    if (!model) {
        fprintf(stderr, "Failed to open %s: %s\n", model_path, err);
        return 1;
    }
    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(model, &cfg) == 0);

    LilaAsiSession *sess = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    assert(sess != NULL);

    AsiTelBus *bus = asi_tel_bus_create(4096, ASI_TEL_LIGHT, ASI_TEL_MASK_LIGHT);
    assert(bus != NULL);
    lila_asi_session_set_telemetry(sess, bus);

    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    assert(tok != NULL);

    const char *prompt = "The capital of France is";
    int32_t ids[64];
    uint64_t t_tok0 = asi_monotonic_ns();
    int32_t n_prompt = lila_asi_tok_encode(tok, prompt, strlen(prompt),
                                           LILA_ASI_TOK_ENCODE_RAW, ids, 64);
    uint64_t t_tok1 = asi_monotonic_ns();
    assert(n_prompt > 0);

    AsiTelEvent tev;
    memset(&tev, 0, sizeof(tev));
    tev.dur_ns = t_tok1 - t_tok0;
    tev.session_id = 1u;
    tev.token_idx = -1;
    tev.layer_idx = -1;
    tev.event_type = ASI_TEL_EVT_TOKENIZE;
    tev.category = ASI_TEL_CAT_TOKENIZE;
    tev.level = ASI_TEL_LIGHT;
    tev.provenance = ASI_SIG_MEASURED;
    tev.data.tokenize.input_bytes = (uint32_t)strlen(prompt);
    tev.data.tokenize.output_tokens = (uint32_t)n_prompt;
    tev.data.tokenize.vocab_size = cfg.vocab_size;
    asi_tel_emit(bus, &tev);

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    assert(logits != NULL);

    assert(lila_asi_eval_batch(sess, ids, (uint32_t)n_prompt, 0u, logits) == 0);

    uint64_t rng = 42ULL;
    for (int step = 0; step < 5; ++step) {
        AsiSampleStats sstats;
        int32_t next_id = lila_asi_sample_ex(logits, cfg.vocab_size, 0.0f, 1u, 1.0f, &rng, &sstats);
        assert(next_id >= 0);

        AsiTelEvent sev;
        memset(&sev, 0, sizeof(sev));
        sev.session_id = 1u;
        sev.token_idx = step;
        sev.layer_idx = -1;
        sev.event_type = ASI_TEL_EVT_SAMPLE_STEP;
        sev.category = ASI_TEL_CAT_SAMPLE;
        sev.level = ASI_TEL_LIGHT;
        sev.provenance = ASI_SIG_MEASURED;
        sev.data.sample.token_id = next_id;
        sev.data.sample.top1_logit = sstats.top1_logit;
        sev.data.sample.top2_logit = sstats.top2_logit;
        sev.data.sample.margin = sstats.margin;
        sev.data.sample.top1_logprob = sstats.top1_logprob;
        sev.data.sample.entropy_nats = sstats.entropy;
        sev.data.sample.n_finite = sstats.n_finite;
        lila_asi_tok_decode(tok, &next_id, 1u, sev.data.sample.token_text, sizeof(sev.data.sample.token_text));
        asi_tel_emit(bus, &sev);

        uint32_t pos = (uint32_t)n_prompt + (uint32_t)step;
        assert(lila_asi_eval_token(sess, next_id, pos, logits) == 0);
    }

    AsiTelEvent mev;
    memset(&mev, 0, sizeof(mev));
    mev.session_id = 1u;
    mev.token_idx = -1;
    mev.layer_idx = -1;
    mev.event_type = ASI_TEL_EVT_MEMORY_SAMPLE;
    mev.category = ASI_TEL_CAT_MEMORY;
    mev.level = ASI_TEL_LIGHT;
    mev.provenance = ASI_SIG_MEASURED;
    assert(asi_tel_sample_os_memory(&mev.data.memory) == 0);
    assert(mev.data.memory.vm_rss_bytes > 0ULL);
    asi_tel_emit(bus, &mev);

    lila_asi_session_reset(sess);
    lila_asi_session_free(sess);

    int counts[32] = {0};
    drain_and_verify(bus, counts, 0);
    asi_tel_stats(bus, &st);
    printf("Stage 1 events: MODEL_OPEN=%d SESSION_CREATE=%d KERNEL_INFO=%d TOKENIZE=%d PREFILL=%d DECODE=%d SAMPLE=%d MEMORY=%d RESET=%d FREE=%d | dropped=%llu\n",
           counts[ASI_TEL_EVT_MODEL_OPEN], counts[ASI_TEL_EVT_SESSION_CREATE],
           counts[ASI_TEL_EVT_KERNEL_INFO], counts[ASI_TEL_EVT_TOKENIZE],
           counts[ASI_TEL_EVT_PREFILL_STEP], counts[ASI_TEL_EVT_DECODE_STEP],
           counts[ASI_TEL_EVT_SAMPLE_STEP], counts[ASI_TEL_EVT_MEMORY_SAMPLE],
           counts[ASI_TEL_EVT_SESSION_RESET], counts[ASI_TEL_EVT_SESSION_FREE],
           (unsigned long long)st.dropped);

    assert(counts[ASI_TEL_EVT_MODEL_OPEN] == 1);
    assert(counts[ASI_TEL_EVT_SESSION_CREATE] == 1);
    assert(counts[ASI_TEL_EVT_KERNEL_INFO] == 1);
    assert(counts[ASI_TEL_EVT_TOKENIZE] == 1);
    assert(counts[ASI_TEL_EVT_PREFILL_STEP] == 1);
    assert(counts[ASI_TEL_EVT_DECODE_STEP] == 5);
    assert(counts[ASI_TEL_EVT_SAMPLE_STEP] == 5);
    assert(counts[ASI_TEL_EVT_MEMORY_SAMPLE] == 1);
    assert(counts[ASI_TEL_EVT_SESSION_RESET] == 1);
    assert(counts[ASI_TEL_EVT_SESSION_FREE] == 1);
    assert(st.dropped == 0ULL);

    free(logits);
    lila_asi_tok_free(tok);
    asi_tel_bus_destroy(bus);
    lila_asi_close(model);
    printf("\nSTAGE 1 VERIFICATION PASSED.\n");
    return 0;
}
