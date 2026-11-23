/* Appended to the generated E02 test after E01's shared checks. Equal weight
 * rows make repeated candidates and exact ties deliberate rather than random.
 * This uses the same input stride and compares against the original full head.
 */
static void test_probe_edges(int lanes, int mode) {
    const int rows = 513, bpr = 4;
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    uint8_t *weights = malloc((size_t)rows * row_bytes);
    LilaQ8KBlock *qx = lila_q8k_alloc((size_t)lanes * bpr);
    float *input = malloc((size_t)lanes * bpr * QK_K * sizeof(float));
    float *reference = malloc((size_t)lanes * rows * sizeof(float));
    float *out = malloc((size_t)lanes * rows * sizeof(float));
    assert(weights && qx && input && reference && out);
    for (int b = 0; b < bpr; ++b) {
        uint8_t *block = weights + (size_t)b * Q6_K_BLOCK_SIZE;
        for (int i = 0; i < 192; ++i) block[i] = (uint8_t)random_u32();
        for (int i = 192; i < 208; ++i)
            block[i] = (uint8_t)((int)(random_u32() % 31) - 15);
        const uint16_t scale = fp32_to_fp16(0.005f);
        memcpy(block + 208, &scale, sizeof(scale));
    }
    for (int row = 1; row < rows; ++row)
        memcpy(weights + (size_t)row * row_bytes, weights, row_bytes);
    for (int i = 0; i < lanes * bpr * QK_K; ++i)
        input[i] = ((int)(random_u32() % 2049) - 1024) * 0.003f;
    for (int j = 0; j < lanes; ++j)
        quantize_vec_q8k_strided(qx + j, lanes,
            input + (size_t)j * bpr * QK_K, bpr * QK_K);
    q6k_matmul_batch_q8k_split_range(reference, reference + rows, weights,
                                    qx, lanes, 0, rows, rows, bpr);

    int32_t ids[3] = {0, 0, 0};
    unsigned expected = (unsigned)lanes;
    for (int j = 0; j + 1 < lanes; ++j) {
        assert(argmax(reference + (size_t)j * rows, rows) == 0);
        ids[j] = mode == 1 || (mode == 2 && j % 2) ? rows - 1 : 0;
        if (ids[j] && expected == (unsigned)lanes) expected = (unsigned)j + 1;
    }
    LilaSvState *state = lila_sv_prepare_q6(weights, qx, lanes, rows, bpr, ids);
    assert(state);
    for (int j = 0; j + 1 < lanes; ++j)
        assert(!memcmp(&state->candidate_scores[j],
            &reference[(size_t)j * rows + ids[j]], sizeof(float)));
    if (mode == 2 && lanes >= 3)
        assert(lila_sv_active_lanes(state) == 2); /* Equal-score, lower-ID rival. */
    for (int i = 0; i < lanes * rows; ++i) out[i] = NAN;
    const uint64_t evaluated = lila_sv_q6_range(out, out + rows, weights,
                                                qx, lanes, 0, rows, rows, bpr, state);
    assert(lila_sv_active_lanes(state) == expected);
    assert(evaluated <= (uint64_t)lanes * rows);
    for (unsigned j = 0; j < expected; ++j)
        assert(!memcmp(out + (size_t)j * rows, reference + (size_t)j * rows,
                       (size_t)rows * sizeof(float)));
    lila_sv_free(state);

    int32_t invalid[3] = {rows, 0, 0};
    assert(!lila_sv_prepare_q6(weights, qx, lanes, rows, bpr, invalid));
    invalid[0] = -1;
    assert(!lila_sv_prepare_q6(weights, qx, lanes, rows, bpr, invalid));
    assert(!lila_sv_prepare_q6(weights, qx, lanes, rows, bpr, NULL));
    assert(!lila_sv_prepare_q6(weights, qx, 1, rows, bpr, ids));
    assert(!lila_sv_prepare_q6(weights, qx, 5, rows, bpr, ids));
    assert(!lila_sv_prepare_q6(weights, qx, lanes, 0, bpr, ids));
    assert(!lila_sv_prepare_q6(weights, qx, lanes, rows, 0, ids));
    for (int i = 0; i < lanes * rows; ++i) out[i] = NAN;
    assert(lila_sv_q6_range(out, out + rows, weights, qx, lanes, 0, rows,
                            rows, bpr, NULL) == (uint64_t)lanes * rows);
    assert(!memcmp(out, reference, (size_t)lanes * rows * sizeof(float)));
    free(weights); free(qx); free(input); free(reference); free(out);
}

int main(void) {
    assert(run_base_tests() == 0);
#if defined(__AVX2__)
    for (int lanes = 2; lanes <= 4; ++lanes)
        for (int mode = 0; mode < 3; ++mode) test_probe_edges(lanes, mode);
    puts("PASS: 9 repeated-candidate/tie cases and original-head fallbacks");
#endif
    return 0;
}
