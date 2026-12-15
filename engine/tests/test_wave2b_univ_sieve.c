/*
 * Wave 2B / Exp 8B — Universal Hadamard Sieve test for hidden sizes H = 1024..4096.
 *
 * Plain English: the Sieve is a "quick pre-screen" of the whole dictionary. Instead of
 * scoring all ~150K words exactly, it scores tiny 1-bit/2-bit sketches, keeps the best
 * K candidates, and only scores those exactly. v2.6 only supported H=1024 (Qwen3.5-0.8B);
 * Wave 2B generalizes it to bigger models (2048, 2560 Gemma-2, 3072 Llama-3.2-3B, 4096).
 *
 * Checks per H in {1024, 2048, 2560, 3072, 4096}, weights F32 and Q8_0, modes 1bit and 2bit:
 *   - Top-1 recall: the true best word is always inside the Sieve shortlist (16/16 queries).
 *   - SIMD coarse scores == portable scalar reference (same top-K set).
 *   - ASI_SEC_SIEVE_SKETCH serialize -> zero-copy load gives bit-identical scores.
 *   - Prints CHK lines (top-K hashes) so AVX2 and -march=x86-64 builds can be diffed.
 *   - Timing (skipped with --quick): Sieve stage1+stage2 vs exact Q8_0 full LM-head at V=32768.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_lm_head_candidate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

#define QT_F32 0u
#define QT_Q8_0 8u

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t xs(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }
static inline float urand(void) { return (float)((xs() >> 11) * (1.0 / 9007199254740992.0)); }
static float randn(void)
{
    float u1 = urand(), u2 = urand();
    if (u1 < 1e-12f) u1 = 1e-12f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7FFFFFFFu;
    if (ax >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);
    if (ax < 0x38800000u)
    {
        if (ax < 0x33000000u) return (uint16_t)sign;
        uint32_t shift = 125u - (ax >> 23);
        uint32_t mant = (0x800000u | (ax & 0x7FFFFFu)) >> shift;
        return (uint16_t)(sign | ((mant + 1u) >> 1));
    }
    uint32_t r = ax + 0x00000FFFu + ((ax >> 13) & 1u);
    return (uint16_t)(sign | (((r >> 23) - 112u) << 10) | ((r >> 13) & 0x3FFu));
}
static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, r;
    if (e == 0) { if (!m) r = sign; else { while (!(m & 0x400u)) { m <<= 1; e--; } e++; m &= ~0x400u; r = sign | ((e + 112u) << 23) | (m << 13); } }
    else if (e == 31) r = sign | 0x7F800000u | (m << 13);
    else r = sign | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &r, 4); return f;
}

/* Q8_0: 34 B per 32 values (fp16 scale + 32 x int8). Also writes back the dequantized row. */
static void quant_q8_row(float *row, uint8_t *dst, uint32_t H)
{
    for (uint32_t b = 0; b < H / 32u; ++b)
    {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { float a = fabsf(row[b * 32 + i]); if (a > amax) amax = a; }
        uint16_t d16 = f32_to_f16(amax / 127.0f);
        float d = f16_to_f32(d16), inv = d > 0 ? 1.0f / d : 0.0f;
        uint8_t *blk = dst + (size_t)b * 34u;
        memcpy(blk, &d16, 2);
        for (int i = 0; i < 32; ++i)
        {
            long q = lrintf(row[b * 32 + i] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            ((int8_t *)(blk + 2))[i] = (int8_t)q;
            row[b * 32 + i] = d * (float)q;
        }
    }
}

static float dot_q8_row(const uint8_t *row, const float *x, uint32_t H)
{
    float acc = 0.0f;
    for (uint32_t b = 0; b < H / 32u; ++b)
    {
        const uint8_t *blk = row + (size_t)b * 34u;
        uint16_t d16; memcpy(&d16, blk, 2);
        const int8_t *q = (const int8_t *)(blk + 2);
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += (float)q[i] * x[b * 32 + i];
        acc += f16_to_f32(d16) * s;
    }
    return acc;
}

static uint64_t hash_ids(const int32_t *ids, uint32_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n; ++i) { h ^= (uint64_t)(uint32_t)ids[i]; h *= 1099511628211ull; }
    return h;
}

static void accuracy_case(uint32_t H, uint32_t qt, LilaLhcMode mode, const float *Wf, const uint8_t *Wq, uint32_t V)
{
    const uint8_t *w = (qt == QT_F32) ? (const uint8_t *)Wf : Wq;
    LilaLhcIndex *idx = lila_lhc_build_quant(mode, w, qt, 0, V, H, NULL);
    CHECK(idx, "build H=%u qt=%u mode=%s", H, qt, lila_lhc_mode_name(mode));
    LilaLhcInfo info;
    CHECK(lila_lhc_get_info(idx, &info) == 0, "info");

    const uint32_t K = V / 8u, NQ = 16u;
    float *x = malloc(H * sizeof(float)), *exact = malloc(V * sizeof(float));
    float *cs = malloc(V * sizeof(float)), *cs_ref = malloc(V * sizeof(float)), *cs_ser = malloc(V * sizeof(float));
    int32_t *ids = malloc(K * sizeof(int32_t)), *ids_ref = malloc(K * sizeof(int32_t));
    CHECK(x && exact && cs && cs_ref && cs_ser && ids && ids_ref, "oom");

    /* Serialize once -> 4 KiB aligned buffer -> zero-copy load. */
    size_t need = 0;
    CHECK(lila_lhc_serialize_section(idx, NULL, 0, &need) == 0 && need > 0, "serialize size");
    size_t cap = (need + 4095u) & ~(size_t)4095u;
    uint8_t *sec = aligned_alloc(4096, cap);
    CHECK(sec, "oom sec");
    memset(sec, 0, cap);
    size_t written = 0;
    CHECK(lila_lhc_serialize_section(idx, sec, cap, &written) == 0 && written == need, "serialize");
    LilaLhcIndex *idx2 = lila_lhc_from_serialized(mode, sec, written, qt, 0, V, H);
    CHECK(idx2, "from_serialized H=%u", H);

    uint32_t top1_hits = 0, top10_sum = 0, ser_mismatch = 0, simd_set_mismatch = 0;
    uint64_t chk = 0;
    for (uint32_t q = 0; q < NQ; ++q)
    {
        /* Realistic query: hidden state points toward one target word plus noise. */
        uint32_t t = (uint32_t)(xs() % V);
        for (uint32_t i = 0; i < H; ++i) x[i] = 2.0f * Wf[(size_t)t * H + i] / 0.05f * 0.05f + 0.06f * randn();
        for (uint32_t r = 0; r < V; ++r)
        {
            if (qt == QT_F32)
            {
                const float *row = Wf + (size_t)r * H;
                float s = 0.0f;
                for (uint32_t i = 0; i < H; ++i) s += row[i] * x[i];
                exact[r] = s;
            }
            else exact[r] = dot_q8_row(Wq + (size_t)r * (H / 32u) * 34u, x, H);
        }
        CHECK(lila_lhc_score_coarse(idx, x, cs) == 0, "score");
        CHECK(lila_lhc_score_coarse_scalar(idx, x, cs_ref) == 0, "score scalar");
        CHECK(lila_lhc_score_coarse(idx2, x, cs_ser) == 0, "score ser");
        if (memcmp(cs, cs_ser, V * sizeof(float)) != 0) ser_mismatch++;
        CHECK(lila_lhc_select_topk(cs, V, K, ids) == 0, "topk");
        CHECK(lila_lhc_select_topk(cs_ref, V, K, ids_ref) == 0, "topk ref");
        if (memcmp(ids, ids_ref, K * sizeof(int32_t)) != 0) simd_set_mismatch++;
        chk ^= hash_ids(ids, K) + q;

        LilaLhcEvalMetrics m;
        CHECK(lila_lhc_evaluate_metrics(idx, exact, cs, K, &m) == 0, "metrics");
        top1_hits += m.top1_match ? 1u : 0u;
        top10_sum += m.top10_recall_count;
    }
    printf("   H=%-4u %-4s %-8s sketch=%7.2f KiB/1Krows  top1=%2u/%u top10=%5.1f%%  simd==scalar(topK) %s  serialize==live %s\n",
           H, qt == QT_F32 ? "F32" : "Q8_0", lila_lhc_mode_name(mode),
           (double)info.total_sketch_bytes / 1024.0 / ((double)V / 1000.0),
           top1_hits, NQ, 100.0 * top10_sum / (NQ * 10.0),
           simd_set_mismatch ? "NO" : "yes", ser_mismatch ? "NO" : "yes");
    printf("CHK H=%u qt=%u mode=%d topk_hash=%016llx\n", H, qt, (int)mode, (unsigned long long)chk);
    CHECK(top1_hits == NQ, "top-1 recall %u/%u at H=%u", top1_hits, NQ, H);
    CHECK(ser_mismatch == 0, "serialized sketch scores differ at H=%u", H);
    CHECK(simd_set_mismatch == 0, "SIMD vs scalar top-K differ at H=%u", H);

    lila_lhc_free(idx2);
    free(sec);
    lila_lhc_free(idx);
    free(x); free(exact); free(cs); free(cs_ref); free(cs_ser); free(ids); free(ids_ref);
}

static void timing_case(uint32_t H, uint32_t V)
{
    size_t rb = (size_t)(H / 32u) * 34u;
    uint8_t *Wq = malloc(rb * V);
    float *row = malloc(H * sizeof(float)), *x = malloc(H * sizeof(float));
    float *exact = malloc(V * sizeof(float)), *cs = malloc(V * sizeof(float));
    const uint32_t K = 2048u;
    int32_t *ids = malloc(K * sizeof(int32_t));
    CHECK(Wq && row && x && exact && cs && ids, "oom timing");
    for (uint32_t r = 0; r < V; ++r)
    {
        for (uint32_t i = 0; i < H; ++i) row[i] = 0.05f * randn();
        quant_q8_row(row, Wq + (size_t)r * rb, H);
    }
    for (uint32_t i = 0; i < H; ++i) x[i] = randn();
    LilaLhcIndex *idx = lila_lhc_build_quant(LILA_LHC_MODE_1BIT, Wq, QT_Q8_0, 0, V, H, NULL);
    CHECK(idx, "timing build H=%u", H);

    const int REP = 5;
    double t_exact = 1e30, t_s1 = 1e30, t_s2 = 1e30;
    volatile float sink = 0.0f;
    for (int rep = 0; rep < REP; ++rep)
    {
        double t0 = now_ms();
        for (uint32_t r = 0; r < V; ++r) exact[r] = dot_q8_row(Wq + (size_t)r * rb, x, H);
        double t1 = now_ms();
        lila_lhc_score_coarse(idx, x, cs);
        lila_lhc_select_topk(cs, V, K, ids);
        double t2 = now_ms();
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += dot_q8_row(Wq + (size_t)ids[k] * rb, x, H);
        double t3 = now_ms();
        sink += acc + exact[0];
        if (t1 - t0 < t_exact) t_exact = t1 - t0;
        if (t2 - t1 < t_s1) t_s1 = t2 - t1;
        if (t3 - t2 < t_s2) t_s2 = t3 - t2;
    }
    (void)sink;
    printf("   H=%-4u V=%u (1 thread): exact Q8_0 LM-head %.2f ms | Sieve stage1 %.2f ms + stage2(K=%u) %.2f ms = %.2f ms -> %.2fx faster\n",
           H, V, t_exact, t_s1, K, t_s2, t_s1 + t_s2, t_exact / (t_s1 + t_s2));
    lila_lhc_free(idx);
    free(Wq); free(row); free(x); free(exact); free(cs); free(ids);
}

int main(int argc, char **argv)
{
    int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);
    const uint32_t Hs[5] = {1024, 2048, 2560, 3072, 4096};
    const uint32_t V = 8192;
    printf("[wave2b_sieve] 1. Accuracy, SIMD==scalar, serialize round-trip (V=%u, K=V/8, 16 queries)...\n", V);
    for (int h = 0; h < 5; ++h)
    {
        uint32_t H = Hs[h];
        float *Wf = malloc((size_t)V * H * sizeof(float));
        float *Wd = malloc((size_t)V * H * sizeof(float));
        uint8_t *Wq = malloc((size_t)V * (H / 32u) * 34u);
        CHECK(Wf && Wd && Wq, "oom H=%u", H);
        for (size_t i = 0; i < (size_t)V * H; ++i) Wf[i] = 0.05f * randn();
        memcpy(Wd, Wf, (size_t)V * H * sizeof(float));
        for (uint32_t r = 0; r < V; ++r) quant_q8_row(Wd + (size_t)r * H, Wq + (size_t)r * (H / 32u) * 34u, H);
        accuracy_case(H, QT_F32, LILA_LHC_MODE_1BIT, Wf, Wq, V);
        accuracy_case(H, QT_F32, LILA_LHC_MODE_2BIT, Wf, Wq, V);
        accuracy_case(H, QT_Q8_0, LILA_LHC_MODE_1BIT, Wd, Wq, V);
        accuracy_case(H, QT_Q8_0, LILA_LHC_MODE_2BIT, Wd, Wq, V);
        free(Wf); free(Wd); free(Wq);
    }
    if (!quick)
    {
        printf("[wave2b_sieve] 2. Speed: Sieve vs exact Q8_0 LM-head (V=32768)...\n");
        for (int h = 0; h < 5; ++h) timing_case(Hs[h], 32768u);
    }
    printf("ALL WAVE 2B UNIVERSAL SIEVE TESTS PASSED.\n");
    return 0;
}
