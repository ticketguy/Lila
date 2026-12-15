#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lila_asi.h"

/* Unseen evaluation corpora (>2048 tokens total across Prose, Code, JSON chunks <= 512 tokens) */
static const char *PROSE_TEXT_1 =
    "Throughout the history of numerical computing, memory bandwidth has repeatedly emerged as the "
    "primary bottleneck for dense linear algebra on general-purpose processors. While arithmetic "
    "throughput in modern vector units has scaled dramatically through wider SIMD registers and "
    "fused multiply-add pipelines, off-chip DRAM latency and channel concurrency have grown at a "
    "much slower pace. Consequently, autoregressive language model decoding—which performs one "
    "matrix-vector product per layer for every generated token—operates squarely in the memory-"
    "bandwidth-bound regime. Reducing the byte footprint of each weight matrix via blockwise "
    "quantization directly translates into higher token generation rates, provided that the "
    "dequantization arithmetic can be fused into registers without introducing branch mispredictions, "
    "unaligned loads, or redundant cache-line transfers.\n\n"
    "In hybrid architectures combining linear-time recurrent state-space layers with periodic "
    "full-attention layers, the memory access pattern exhibits two distinct phases. During prompt "
    "prefill, multiple tokens are processed simultaneously, allowing weight tiles loaded from DRAM "
    "to be reused across the batch dimension in L1 and L2 caches. During single-token decode, "
    "however, batch size collapses to one, and every byte of the model weights must be streamed "
    "from main memory for a single activation vector. Self-speculative decoding bridges this gap "
    "by verifying a small batch of draft tokens in one shared weight pass, converting a bandwidth-"
    "bound matvec into a register-tiled small-batch matmul.";

static const char *PROSE_TEXT_2 =
    "A rigorous performance evaluation requires strict isolation between software changes and "
    "measurement artifacts. When comparing two engine builds on a multi-core workstation or "
    "virtualized Linux environment, background daemon activity, thermal throttling, and CPU "
    "frequency scaling can easily introduce ten to twenty percent variance between consecutive "
    "runs. Pinning worker threads to distinct physical cores avoids hyper-threading contention "
    "on shared execution ports and L1 data caches, while interleaving candidate and baseline "
    "executions in an alternating A-B-A-B sequence cancels out slow thermal or load drifts. "
    "Warming the operating system page cache prior to timed trials ensures that cold-start "
    "filesystem I/O does not masquerade as compute latency. Finally, reporting non-parametric "
    "summary statistics—such as median, interquartile range, and ninety-fifth percentile—alongside "
    "the arithmetic mean provides an honest view of both typical throughput and tail behavior.";

static const char *CODE_TEXT_1 =
    "#include <math.h>\n"
    "#include <stdint.h>\n"
    "#include <stddef.h>\n\n"
    "typedef struct {\n"
    "    float mean;\n"
    "    float m2;\n"
    "    uint64_t count;\n"
    "} WelfordState;\n\n"
    "void welford_update(WelfordState *st, double x) {\n"
    "    st->count++;\n"
    "    double delta = x - (double)st->mean;\n"
    "    st->mean = (float)((double)st->mean + delta / (double)st->count);\n"
    "    double delta2 = x - (double)st->mean;\n"
    "    st->m2 += (float)(delta * delta2);\n"
    "}\n\n"
    "double welford_variance(const WelfordState *st) {\n"
    "    return (st->count > 1) ? ((double)st->m2 / (double)(st->count - 1)) : 0.0;\n"
    "}\n\n"
    "static inline uint64_t splitmix64(uint64_t *state) {\n"
    "    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);\n"
    "    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;\n"
    "    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;\n"
    "    return z ^ (z >> 31);\n"
    "}\n";

static const char *CODE_TEXT_2 =
    "import math\n"
    "from dataclasses import dataclass\n"
    "from typing import List, Tuple\n\n"
    "@dataclass\n"
    "class QuantStats:\n"
    "    ppl: float\n"
    "    mean_kl: float\n"
    "    top1_match: float\n"
    "    top5_match: float\n"
    "    tokens: int\n\n"
    "def compute_kl_and_nll(ref_logits: List[float], test_logits: List[float], target_id: int) -> Tuple[float, float]:\n"
    "    m_ref = max(ref_logits)\n"
    "    m_test = max(test_logits)\n"
    "    exp_ref = [math.exp(x - m_ref) for x in ref_logits]\n"
    "    exp_test = [math.exp(x - m_test) for x in test_logits]\n"
    "    z_ref = sum(exp_ref)\n"
    "    z_test = sum(exp_test)\n"
    "    log_z_ref = m_ref + math.log(z_ref)\n"
    "    log_z_test = m_test + math.log(z_test)\n"
    "    kl = 0.0\n"
    "    for i in range(len(ref_logits)):\n"
    "        p = exp_ref[i] / z_ref\n"
    "        if p > 1e-12:\n"
    "            kl += p * ((ref_logits[i] - log_z_ref) - (test_logits[i] - log_z_test))\n"
    "    nll = -(test_logits[target_id] - log_z_test)\n"
    "    return kl, nll\n";

static const char *JSON_TEXT_1 =
    "{\n"
    "  \"experiment\": \"asi_v27_candidate_ab\",\n"
    "  \"hardware\": {\n"
    "    \"architecture\": \"x86_64\",\n"
    "    \"isa\": [\"avx2\", \"fma\", \"f16c\"],\n"
    "    \"physical_cores\": 2,\n"
    "    \"logical_threads\": 4,\n"
    "    \"dram_ceiling_gbps\": 12.25\n"
    "  },\n"
    "  \"configurations\": [\n"
    "    {\"id\": \"q6k_v26\", \"quant\": \"Q6_K\", \"mb_per_tok\": 442.20, \"spec_b\": 3},\n"
    "    {\"id\": \"q4r_v26_col50\", \"quant\": \"Q4_REPACK\", \"layout\": \"col_major\", \"keep\": 0.5, \"mb_per_tok\": 274.96},\n"
    "    {\"id\": \"q4r_v27_dense\", \"quant\": \"Q4_REPACK\", \"layout\": \"row_major\", \"keep\": 1.0, \"mb_per_tok\": 298.36}\n"
    "  ],\n"
    "  \"validation_gates\": {\n"
    "    \"greedy_token_parity_q6k\": true,\n"
    "    \"speculative_parity\": true,\n"
    "    \"min_eval_tokens\": 2048,\n"
    "    \"zero_production_edits\": true\n"
    "  }\n"
    "}\n";

static const char *JSON_TEXT_2 =
    "{\n"
    "  \"telemetry_batch\": [\n"
    "    {\"run\": 1, \"domain\": \"prose\", \"prefill_ms\": 18.42, \"decode_ms\": 642.10, \"accepted\": 30, \"drafted\": 30},\n"
    "    {\"run\": 2, \"domain\": \"code\", \"prefill_ms\": 19.05, \"decode_ms\": 658.44, \"accepted\": 29, \"drafted\": 30},\n"
    "    {\"run\": 3, \"domain\": \"json\", \"prefill_ms\": 17.88, \"decode_ms\": 631.90, \"accepted\": 30, \"drafted\": 30},\n"
    "    {\"run\": 4, \"domain\": \"prose\", \"prefill_ms\": 18.11, \"decode_ms\": 645.02, \"accepted\": 30, \"drafted\": 30},\n"
    "    {\"run\": 5, \"domain\": \"code\", \"prefill_ms\": 18.90, \"decode_ms\": 651.77, \"accepted\": 30, \"drafted\": 30},\n"
    "    {\"run\": 6, \"domain\": \"json\", \"prefill_ms\": 18.01, \"decode_ms\": 635.20, \"accepted\": 30, \"drafted\": 30}\n"
    "  ],\n"
    "  \"summary\": {\n"
    "    \"total_runs\": 15,\n"
    "    \"warmups_discarded\": 2,\n"
    "    \"pinned_cores\": [0, 2],\n"
    "    \"lock_file\": \"/tmp/asi_bench.lock\"\n"
    "  }\n"
    "}\n";

static const char *PROSE_TEXT_3 =
    "Modern CPU microarchitectures rely on hardware prefetchers to hide DRAM latency, but "
    "stream-based prefetchers only trigger reliably when memory accesses follow sequential "
    "cache-line strides within a single 4 KiB page. When a matrix-vector kernel processes "
    "multiple rows concurrently or skips across non-contiguous column blocks, software "
    "prefetch instructions placed two rows ahead ensure that the next weight row's cache "
    "lines are already in flight to L2 while the current row is being unpacked and accumulated. "
    "In 4-bit quantized formats where each block packs 64 weights into 34 bytes, a 1024-column "
    "row spans 544 bytes—roughly nine 64-byte cache lines—so issuing a single prefetch at "
    "offset zero leaves eighty-eight percent of the row unprefetched. Stepping software "
    "prefetches at 128-byte intervals across the full row width saturates the hardware fill "
    "buffers without exceeding the L1 miss-status holding register limit.\n\n"
    "Equally important on virtualized x86_64 hosts is avoiding serializing instructions inside "
    "inner loops. Every CPUID or XGETBV instruction traps into the hypervisor on certain "
    "virtual machine monitors, incurring thousands of cycles of VM-exit latency. Memoizing "
    "ISA capability flags in an atomic static variable converts tens of thousands of traps "
    "per token into a single relaxed load from the L1 data cache.";

static const char *CODE_TEXT_3 =
    "#include <immintrin.h>\n"
    "#include <stdint.h>\n\n"
    "static inline float hsum_avx2(__m256 v) {\n"
    "    __m128 hi = _mm256_extractf128_ps(v, 1);\n"
    "    __m128 lo = _mm256_castps256_ps128(v);\n"
    "    __m128 s = _mm_add_ps(lo, hi);\n"
    "    s = _mm_hadd_ps(s, s);\n"
    "    s = _mm_hadd_ps(s, s);\n"
    "    return _mm_cvtss_f32(s);\n"
    "}\n\n"
    "void rmsnorm_f32(float *out, const float *x, const float *w, int n, float eps) {\n"
    "    __m256 vss = _mm256_setzero_ps();\n"
    "    int i = 0;\n"
    "    for (; i + 7 < n; i += 8) {\n"
    "        __m256 vx = _mm256_loadu_ps(x + i);\n"
    "        vss = _mm256_fmadd_ps(vx, vx, vss);\n"
    "    }\n"
    "    float ss = hsum_avx2(vss);\n"
    "    for (; i < n; ++i) ss += x[i] * x[i];\n"
    "    float inv = 1.0f / sqrtf(ss / (float)n + eps);\n"
    "    __m256 vinv = _mm256_set1_ps(inv);\n"
    "    for (i = 0; i + 7 < n; i += 8) {\n"
    "        __m256 vx = _mm256_loadu_ps(x + i);\n"
    "        __m256 vw = _mm256_loadu_ps(w + i);\n"
    "        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));\n"
    "    }\n"
    "    for (; i < n; ++i) out[i] = x[i] * inv * w[i];\n"
    "}\n";

static const char *JSON_TEXT_3 =
    "{\n"
    "  \"layer_profile\": [\n"
    "    {\"layer\": 0, \"type\": \"deltanet\", \"proj_ms\": 0.41, \"ssm_ms\": 0.18, \"ffn_ms\": 0.52},\n"
    "    {\"layer\": 1, \"type\": \"deltanet\", \"proj_ms\": 0.39, \"ssm_ms\": 0.17, \"ffn_ms\": 0.51},\n"
    "    {\"layer\": 2, \"type\": \"deltanet\", \"proj_ms\": 0.40, \"ssm_ms\": 0.18, \"ffn_ms\": 0.50},\n"
    "    {\"layer\": 3, \"type\": \"full_attn\", \"proj_ms\": 0.36, \"attn_ms\": 0.14, \"ffn_ms\": 0.51}\n"
    "  ],\n"
    "  \"sieve\": {\"mode\": \"1bit1024\", \"k\": 2048, \"recall_pct\": 99.4, \"lm_head_ms\": 4.25},\n"
    "  \"memory_layout\": {\"ffn_down\": \"row_major_q4_repack\", \"dense\": true, \"crc64_ok\": true}\n"
    "}\n";

static const char *PROSE_TEXT_4 =
    "When evaluating quantized language models, perplexity alone can mask subtle distributional "
    "shifts in rare tokens or formatting delimiters. Measuring the Kullback-Leibler divergence "
    "between the full-vocabulary softmax distribution of the quantized model and the unpruned "
    "reference distribution across thousands of diverse tokens—spanning natural language prose, "
    "imperative systems code, and nested structured JSON—reveals whether quantization noise "
    "degrades calibration evenly or introduces domain-specific regressions. Combining KL "
    "divergence with Top-1 and Top-5 argmax agreement rates provides a complete picture of "
    "both greedy decoding stability and sampling fidelity.";

typedef struct {
    const char *domain;
    const char *text;
} EvalChunk;

typedef struct {
    double nll_q6k;
    double nll_test;
    double kl_sum;
    uint32_t top1_match;
    uint32_t top5_match;
    uint32_t count;
} DomainAcc;

static void eval_step_metrics(const float *ref_logits, const float *test_logits, uint32_t V, int32_t target,
                              DomainAcc *acc) {
    float max_r = ref_logits[0], max_t = test_logits[0];
    int32_t arg_r = 0, arg_t = 0;
    for (uint32_t i = 1; i < V; ++i) {
        if (ref_logits[i] > max_r) { max_r = ref_logits[i]; arg_r = (int32_t)i; }
        if (test_logits[i] > max_t) { max_t = test_logits[i]; arg_t = (int32_t)i; }
    }
    if (arg_r == arg_t) acc->top1_match++;

    /* Top-5 match: is arg_r in top-5 of test_logits? */
    float ref_winner_in_test = test_logits[arg_r];
    int greater = 0;
    for (uint32_t i = 0; i < V; ++i) {
        if (test_logits[i] > ref_winner_in_test) {
            greater++;
            if (greater >= 5) break;
        }
    }
    if (greater < 5) acc->top5_match++;

    double sum_r = 0.0, sum_t = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        sum_r += exp((double)ref_logits[i] - (double)max_r);
        sum_t += exp((double)test_logits[i] - (double)max_t);
    }
    double lzr = (double)max_r + log(sum_r);
    double lzt = (double)max_t + log(sum_t);

    double kl = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        double lr = (double)ref_logits[i] - lzr;
        double p = exp(lr);
        if (p > 1e-12) {
            double lt = (double)test_logits[i] - lzt;
            kl += p * (lr - lt);
        }
    }
    acc->nll_q6k += -((double)ref_logits[target] - lzr);
    acc->nll_test += -((double)test_logits[target] - lzt);
    acc->kl_sum += kl;
    acc->count++;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <q6k_ref.asi> <test.asi> [threads=2]\n", argv[0]);
        return 1;
    }
    const char *ref_path = argv[1];
    const char *test_path = argv[2];
    uint32_t threads = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 2u;

    /* Force exact full-vocab logits & SPEC=0 */
    setenv("LILA_ASI_LMHEAD_MODE", "off", 1);
    setenv("LILA_ASI_SPECULATIVE", "0", 1);

    char err[512] = {0};
    LilaAsiModel *m_ref = lila_asi_open(ref_path, err, sizeof(err));
    if (!m_ref) { fprintf(stderr, "open ref failed: %s\n", err); return 2; }
    LilaAsiModel *m_test = lila_asi_open(test_path, err, sizeof(err));
    if (!m_test) { fprintf(stderr, "open test failed: %s\n", err); return 2; }

    AsiV2ModelConfig cfg;
    lila_asi_model_info(m_ref, &cfg);
    uint32_t V = cfg.vocab_size;

    LilaAsiTokenizer *tok = lila_asi_tok_create(m_ref);
    LilaAsiSession *s_ref = lila_asi_session_create(m_ref, 1024, threads, err, sizeof(err));
    LilaAsiSession *s_test = lila_asi_session_create(m_test, 1024, threads, err, sizeof(err));
    if (!tok || !s_ref || !s_test) { fprintf(stderr, "init failed\n"); return 2; }

    /* Repeat/combine chunks into independent <= 512-tok chunks to reach >= 2,048 evaluated tokens */
    EvalChunk base_chunks[10] = {
        {"prose", PROSE_TEXT_1},
        {"code",  CODE_TEXT_1},
        {"json",  JSON_TEXT_1},
        {"prose", PROSE_TEXT_2},
        {"code",  CODE_TEXT_2},
        {"json",  JSON_TEXT_2},
        {"prose", PROSE_TEXT_3},
        {"code",  CODE_TEXT_3},
        {"json",  JSON_TEXT_3},
        {"prose", PROSE_TEXT_4},
    };

    float *log_ref = (float *)malloc((size_t)V * sizeof(float));
    float *log_test = (float *)malloc((size_t)V * sizeof(float));
    int32_t ids[512];

    DomainAcc dom_acc[3] = {0}; /* 0=prose, 1=code, 2=json */
    DomainAcc total = {0};

    for (int cidx = 0; cidx < 10; ++cidx) {
        int d_idx = (strcmp(base_chunks[cidx].domain, "prose") == 0) ? 0 :
                    (strcmp(base_chunks[cidx].domain, "code") == 0) ? 1 : 2;
        int32_t n = lila_asi_tok_encode(tok, base_chunks[cidx].text, strlen(base_chunks[cidx].text),
                                        LILA_ASI_TOK_ENCODE_RAW, ids, 512);
        if (n < 2) { fprintf(stderr, "encode failed\n"); return 2; }

        lila_asi_session_reset(s_ref);
        lila_asi_session_reset(s_test);

        for (int32_t pos = 0; pos < n - 1; ++pos) {
            if (lila_asi_eval_token(s_ref, ids[pos], (uint32_t)pos, log_ref) != 0) return 3;
            if (lila_asi_eval_token(s_test, ids[pos], (uint32_t)pos, log_test) != 0) return 3;
            eval_step_metrics(log_ref, log_test, V, ids[pos + 1], &dom_acc[d_idx]);
            eval_step_metrics(log_ref, log_test, V, ids[pos + 1], &total);
        }
        fprintf(stderr, "chunk %d/10 (%s, n=%d) -> total_eval=%u\n", cidx + 1, base_chunks[cidx].domain, n - 1, total.count);
    }

    const char *dnames[3] = {"prose", "code", "json"};
    for (int d = 0; d < 3; ++d) {
        DomainAcc *a = &dom_acc[d];
        printf("DOMAIN %s tokens=%u q6k_ppl=%.4f test_ppl=%.4f mean_kl=%.6f top1=%.4f%% (%u/%u) top5=%.4f%% (%u/%u)\n",
               dnames[d], a->count,
               exp(a->nll_q6k / (double)a->count),
               exp(a->nll_test / (double)a->count),
               a->kl_sum / (double)a->count,
               100.0 * (double)a->top1_match / (double)a->count, a->top1_match, a->count,
               100.0 * (double)a->top5_match / (double)a->count, a->top5_match, a->count);
    }
    printf("OVERALL tokens=%u q6k_ppl=%.4f test_ppl=%.4f mean_kl=%.6f top1=%.4f%% (%u/%u) top5=%.4f%% (%u/%u)\n",
           total.count,
           exp(total.nll_q6k / (double)total.count),
           exp(total.nll_test / (double)total.count),
           total.kl_sum / (double)total.count,
           100.0 * (double)total.top1_match / (double)total.count, total.top1_match, total.count,
           100.0 * (double)total.top5_match / (double)total.count, total.top5_match, total.count);

    free(log_ref);
    free(log_test);
    lila_asi_session_free(s_ref);
    lila_asi_session_free(s_test);
    lila_asi_tok_free(tok);
    lila_asi_close(m_ref);
    lila_asi_close(m_test);
    return 0;
}
