#include "q4k.h"
#include "q6_head_verify_internal.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>

static uint32_t rng = 0x19a137fu;
static uint32_t random_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return best;
}

typedef struct { LilaSvState *state; unsigned position; } Witness;
static void *observe_many(void *opaque) {
    Witness *w = opaque;
    for (int i = 0; i < 10000; ++i)
        lila_sv_observe(w->state, w->position, 1, 2.0f);
    return NULL;
}

static void test_frontier(void) {
    int32_t ids[3] = {10, 20, 30};
    float scores[3] = {1.0f, 1.0f, 1.0f};
    assert(lila_sv_abi_version() == 1);
    assert(!lila_sv_create(1, ids, scores));
    assert(!lila_sv_create(5, ids, scores));
    assert(!lila_sv_create(4, NULL, scores));
    assert(lila_sv_active_lanes(NULL) == 0);
    LilaSvState *s = lila_sv_create(4, ids, scores);
    assert(s && (uintptr_t)s % 64 == 0);
    assert(!lila_sv_observe(s, 0, 11, 1.0f));
    assert(!lila_sv_observe(s, 0, 1, NAN));
    assert(!lila_sv_observe(s, 3, 1, 2.0f));
    assert(!lila_sv_observe(s, 0, -1, 2.0f));
    assert(lila_sv_active_lanes(s) == 4);
    assert(lila_sv_observe(s, 2, 29, 1.0f));
    assert(lila_sv_active_lanes(s) == 3);
    assert(lila_sv_observe(s, 1, 21, 2.0f));
    assert(lila_sv_active_lanes(s) == 2);
    assert(lila_sv_observe(s, 0, 9, 1.0f));
    assert(lila_sv_active_lanes(s) == 1);
    lila_sv_free(s);

    scores[0] = NAN; scores[1] = INFINITY; scores[2] = -INFINITY;
    s = lila_sv_create(4, ids, scores);
    for (unsigned i = 0; i < 3; ++i) assert(!lila_sv_observe(s, i, 0, 10.0f));
    assert(lila_sv_active_lanes(s) == 4);
    lila_sv_free(s);

    scores[0] = scores[1] = scores[2] = 1.0f;
    for (int round = 0; round < 20; ++round) {
        s = lila_sv_create(4, ids, scores);
        pthread_t threads[6]; Witness witnesses[6];
        for (unsigned i = 0; i < 6; ++i) {
            witnesses[i] = (Witness){s, i % 3};
            assert(!pthread_create(&threads[i], NULL, observe_many, &witnesses[i]));
        }
        for (int i = 0; i < 6; ++i) assert(!pthread_join(threads[i], NULL));
        assert(lila_sv_active_lanes(s) == 1);
        lila_sv_free(s);
    }
}

typedef struct {
    float *out;
    const uint8_t *weights;
    const LilaQ8KBlock *qx;
    LilaSvState *state;
    int lanes, start, end, rows, bpr;
    uint64_t evaluated;
} Range;

static void *stream_range(void *opaque) {
    Range *r = opaque;
    r->evaluated = lila_sv_q6_range(r->out, r->out + r->rows, r->weights, r->qx,
        r->lanes, r->start, r->end, r->rows, r->bpr, r->state);
    return NULL;
}

static void test_matrix(int lanes, int rows, int bpr, int match_prefix, int workers) {
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    uint8_t *weights = malloc((size_t)rows * row_bytes);
    LilaQ8KBlock *qx = lila_q8k_alloc((size_t)lanes * bpr);
    float *input = malloc((size_t)lanes * bpr * QK_K * sizeof(float));
    float *reference = malloc((size_t)lanes * rows * sizeof(float));
    float *out = malloc((size_t)lanes * rows * sizeof(float));
    assert(weights && qx && input && reference && out);
    for (int r = 0; r < rows; ++r) for (int b = 0; b < bpr; ++b) {
        uint8_t *block = weights + (size_t)r * row_bytes + (size_t)b * Q6_K_BLOCK_SIZE;
        for (int i = 0; i < 192; ++i) block[i] = (uint8_t)random_u32();
        for (int i = 192; i < 208; ++i) block[i] = (uint8_t)((int)(random_u32() % 31) - 15);
        uint16_t d = fp32_to_fp16(0.002f * (float)(1 + random_u32() % 20));
        memcpy(block + 208, &d, 2);
    }
    for (int i = 0; i < lanes * bpr * QK_K; ++i)
        input[i] = ((int)(random_u32() % 2049) - 1024) * 0.003f;
    for (int j = 0; j < lanes; ++j)
        quantize_vec_q8k_strided(qx + j, lanes, input + (size_t)j * bpr * QK_K, bpr * QK_K);
    q6k_matmul_batch_q8k_split_range(reference, reference + rows, weights, qx, lanes, 0, rows, rows, bpr);
    int32_t ids[3];
    for (int j = 0; j + 1 < lanes; ++j) {
        ids[j] = argmax(reference + (size_t)j * rows, rows);
        if (j == match_prefix) {
            int worst = 0;
            for (int r = 1; r < rows; ++r)
                if (reference[(size_t)j * rows + r] < reference[(size_t)j * rows + worst]) worst = r;
            assert(worst != ids[j]);
            ids[j] = worst;
        }
    }
    LilaSvState *s = lila_sv_prepare_q6(weights, qx, lanes, rows, bpr, ids);
    assert(s);
    for (int j = 0; j + 1 < lanes; ++j)
        assert(!memcmp(&s->candidate_scores[j], &reference[(size_t)j * rows + ids[j]], sizeof(float)));
    for (int i = 0; i < lanes * rows; ++i) out[i] = NAN;
    uint64_t evaluated = 0;
    if (workers == 1) {
        evaluated = lila_sv_q6_range(out, out + rows, weights, qx, lanes, 0, rows, rows, bpr, s);
    } else {
        pthread_t threads[4]; Range ranges[4];
        for (int t = 0; t < workers; ++t) {
            ranges[t] = (Range){out, weights, qx, s, lanes, rows * t / workers,
                               rows * (t + 1) / workers, rows, bpr, 0};
            assert(!pthread_create(&threads[t], NULL, stream_range, &ranges[t]));
        }
        for (int t = 0; t < workers; ++t) {
            assert(!pthread_join(threads[t], NULL));
            evaluated += ranges[t].evaluated;
        }
    }
    unsigned expected = match_prefix < lanes - 1 ? (unsigned)match_prefix + 1 : (unsigned)lanes;
    assert(lila_sv_active_lanes(s) == expected);
    for (unsigned j = 0; j < expected; ++j) {
        if (memcmp(out + (size_t)j * rows, reference + (size_t)j * rows, (size_t)rows * sizeof(float))) {
            fprintf(stderr, "bit mismatch: B=%d rows=%d bpr=%d prefix=%d workers=%d position=%u\n",
                lanes, rows, bpr, match_prefix, workers, j);
            abort();
        }
    }
    assert(evaluated <= (uint64_t)lanes * rows);
    if (expected == (unsigned)lanes) assert(evaluated == (uint64_t)lanes * rows);
    if (expected < (unsigned)lanes && workers == 1) assert(evaluated < (uint64_t)lanes * rows);
    lila_sv_free(s);
    free(weights); free(qx); free(input); free(reference); free(out);
}

int main(void) {
    test_frontier();
#if defined(__AVX2__)
    const int row_counts[] = {17, 18, 31, 32, 127, 128, 129};
    const int block_counts[] = {1, 2, 4, 8};
    int cases = 0;
    for (int lanes = 2; lanes <= 4; ++lanes)
        for (unsigned r = 0; r < sizeof(row_counts) / sizeof(row_counts[0]); ++r)
            for (unsigned b = 0; b < sizeof(block_counts) / sizeof(block_counts[0]); ++b)
                for (int prefix = 0; prefix < lanes; ++prefix)
                    for (int workers = 1; workers <= 4; workers *= 2) {
                        test_matrix(lanes, row_counts[r], block_counts[b], prefix, workers);
                        ++cases;
                    }
    printf("PASS: frontier/tie/nonfinite/concurrency tests; %d Q6/Q8 exact streaming cases\n", cases);
#else
    puts("PASS: frontier tests; Q6 streaming unavailable on this target");
#endif
    return 0;
}