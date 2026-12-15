#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../asi/asi_vision.h"
#include "../asi/asi_pairing.h"
#include "../asi/asi_v2.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static int read_all(const char *path, uint8_t **out_buf, size_t *out_sz)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -1; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    fclose(f);
    *out_buf = buf;
    *out_sz = (size_t)sz;
    return 0;
}

static int write_all(const char *path, const uint8_t *buf, size_t sz)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t nw = fwrite(buf, 1, sz, f);
    fclose(f);
    return (nw == sz) ? 0 : -1;
}

static void make_rgb(uint8_t *rgb, uint32_t w, uint32_t h)
{
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * 3u;
            rgb[idx + 0] = (uint8_t)((x * 255u) / (w > 1u ? w - 1u : 1u));
            rgb[idx + 1] = (uint8_t)((y * 255u) / (h > 1u ? h - 1u : 1u));
            rgb[idx + 2] = 128u;
        }
    }
}

int main(int argc, char **argv)
{
    const char *sealed_path = (argc > 1) ? argv[1] : "/tmp/test_v8_c_sealed.asiv";
    CHECK(setenv("LILA_ASI_VERIFY_CRC", "1", 1) == 0, "setenv VERIFY_CRC");

    char err[256] = {0};
    LilaAsiVisionModel *vm = lila_asi_vision_open(sealed_path, err, sizeof(err));
    CHECK(vm != NULL, err[0] ? err : "open sealed .asiv failed");
    CHECK(lila_asi_vision_has_pairing(vm) == 1, "sealed .asiv must report has_pairing == 1");

    AsiPairingHeader ph;
    CHECK(lila_asi_vision_pairing_info(vm, &ph) == 0, "pairing_info failed");
    CHECK(memcmp(ph.magic, ASI_PAIRING_MAGIC, 8) == 0, "pairing magic mismatch");
    CHECK(ph.state == ASI_PAIR_STATE_APPROVED && ph.val_passed == 1u, "pairing must be approved & validated");
    CHECK(ph.in_dim == 1024u && ph.out_dim == 512u && ph.target_llm_arch_id == ASI_ARCH_DENSE_LLAMA,
          "pairing dimensions mismatch");

    /* Compat checks: matching DENSE_LLAMA 512 passes, mismatched arch/dim rejected */
    AsiV2ModelConfig llm_ok;
    memset(&llm_ok, 0, sizeof(llm_ok));
    llm_ok.arch_id = ASI_ARCH_DENSE_LLAMA;
    llm_ok.hidden_size = 512u;
    CHECK(lila_asi_vision_check_compat(vm, &llm_ok, err, sizeof(err)) == 0,
          "sealed pairing check_compat must accept DENSE_LLAMA 512");

    AsiV2ModelConfig llm_bad_arch = llm_ok;
    llm_bad_arch.arch_id = ASI_ARCH_DENSE_GEMMA;
    CHECK(lila_asi_vision_check_compat(vm, &llm_bad_arch, err, sizeof(err)) < 0,
          "check_compat must reject DENSE_GEMMA 512");

    AsiV2ModelConfig llm_bad_dim = llm_ok;
    llm_bad_dim.hidden_size = 768u;
    CHECK(lila_asi_vision_check_compat(vm, &llm_bad_dim, err, sizeof(err)) < 0,
          "check_compat must reject DENSE_LLAMA 768");

    /* Target checkpoint SHA-256 check via asi_pairing_check_llm_compat */
    AsiPairingView pv_check;
    uint8_t *raw = NULL;
    size_t raw_sz = 0;
    CHECK(read_all(sealed_path, &raw, &raw_sz) == 0, "read sealed bytes");
    AsiV2Header *fh = (AsiV2Header *)raw;
    AsiV2SectionEntry *secs = (AsiV2SectionEntry *)(raw + fh->section_table_offset);
    int vis_idx = -1, pair_idx = -1;
    for (uint32_t i = 0; i < fh->n_sections; i++) {
        if (secs[i].type == ASI_SEC_VISION) vis_idx = (int)i;
        else if (secs[i].type == ASI_SEC_PAIRING) pair_idx = (int)i;
    }
    CHECK(vis_idx >= 0 && pair_idx >= 0, "find VISION and PAIRING sections");
    CHECK(asi_pairing_validate(raw + secs[pair_idx].offset, (size_t)secs[pair_idx].size,
                               ((const AsiV2VisionHeader *)(raw + secs[vis_idx].offset))->source_fingerprint,
                               &pv_check, err, sizeof(err)) == 0, "asi_pairing_validate failed");

    uint8_t wrong_llm_sha[32];
    memset(wrong_llm_sha, 0xAB, sizeof(wrong_llm_sha));
    CHECK(asi_pairing_check_llm_compat(&pv_check, &llm_ok, ph.target_llm_sha256, err, sizeof(err)) == 0,
          "exact target_llm_sha256 must pass");
    CHECK(asi_pairing_check_llm_compat(&pv_check, &llm_ok, wrong_llm_sha, err, sizeof(err)) < 0,
          "wrong target_llm_sha256 must fail closed");

    /* Paired encode 1T vs 2T determinism */
    uint8_t *rgb = (uint8_t *)malloc(224u * 224u * 3u);
    float *out1 = (float *)calloc(49u * 512u, sizeof(float));
    float *out2 = (float *)calloc(49u * 512u, sizeof(float));
    CHECK(rgb && out1 && out2, "alloc rgb/outs");
    make_rgb(rgb, 224u, 224u);

    AsiImageView iv;
    memset(&iv, 0, sizeof(iv));
    iv.rgb_u8 = rgb; iv.width = 224u; iv.height = 224u; iv.stride_bytes = 224u * 3u;
    uint32_t thw[3] = {0}, ntok = 0;
    CHECK(lila_asi_vision_encode_paired_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u, NULL,
                                            out1, 49u * 512u, thw, &ntok, NULL) == 0, "paired encode 1T failed");
    CHECK(ntok == 49u && thw[0] == 1u && thw[1] == 7u && thw[2] == 7u, "paired encode grid mismatch");
    CHECK(lila_asi_vision_encode_paired_rgb(vm, &iv, 56u * 56u, 448u * 448u, 2u, NULL,
                                            out2, 49u * 512u, thw, &ntok, NULL) == 0, "paired encode 2T failed");
    float max_d = 0.0f;
    for (size_t i = 0; i < 49u * 512u; i++) {
        CHECK(isfinite(out1[i]), "non-finite paired embedding");
        float d = fabsf(out1[i] - out2[i]);
        if (d > max_d) max_d = d;
    }
    printf("PASS: sealed paired encode 1T vs 2T max_abs_diff = %.2e (ntok=%u, out_dim=512)\n", max_d, ntok);
    CHECK(max_d == 0.0f, "paired encode 1T vs 2T must be bitwise identical");
    lila_asi_vision_close(vm);

    /* Negative fail-closed container tests */
    uint8_t *mut = (uint8_t *)malloc(raw_sz);
    CHECK(mut != NULL, "alloc mut");
    char tmp_neg[128];
    snprintf(tmp_neg, sizeof(tmp_neg), "/tmp/test_v8_neg_%d.asiv", (int)getpid());
    AsiV2SectionEntry *msecs = NULL;

    /* 1. Unapproved state=TRAINING with valid CRC */
    memcpy(mut, raw, raw_sz);
    msecs = (AsiV2SectionEntry *)(mut + ((AsiV2Header *)mut)->section_table_offset);
    AsiPairingHeader *mph = (AsiPairingHeader *)(mut + msecs[pair_idx].offset);
    mph->state = ASI_PAIR_STATE_TRAINING;
    msecs[pair_idx].checksum = asi_v2_crc64(mut + msecs[pair_idx].offset, (size_t)msecs[pair_idx].size);
    CHECK(write_all(tmp_neg, mut, raw_sz) == 0, "write state=TRAINING");
    CHECK(lila_asi_vision_open(tmp_neg, err, sizeof(err)) == NULL, "state=TRAINING must fail closed");

    /* 2. val_passed = 0 with valid CRC */
    memcpy(mut, raw, raw_sz);
    mph = (AsiPairingHeader *)(mut + msecs[pair_idx].offset);
    mph->val_passed = 0u;
    msecs[pair_idx].checksum = asi_v2_crc64(mut + msecs[pair_idx].offset, (size_t)msecs[pair_idx].size);
    CHECK(write_all(tmp_neg, mut, raw_sz) == 0, "write val_passed=0");
    CHECK(lila_asi_vision_open(tmp_neg, err, sizeof(err)) == NULL, "val_passed=0 must fail closed");

    /* 3. Wrong source_vision_sha256 with valid CRC */
    memcpy(mut, raw, raw_sz);
    mph = (AsiPairingHeader *)(mut + msecs[pair_idx].offset);
    mph->source_vision_sha256[0] ^= 0x55u;
    msecs[pair_idx].checksum = asi_v2_crc64(mut + msecs[pair_idx].offset, (size_t)msecs[pair_idx].size);
    CHECK(write_all(tmp_neg, mut, raw_sz) == 0, "write wrong vision sha");
    CHECK(lila_asi_vision_open(tmp_neg, err, sizeof(err)) == NULL, "wrong vision sha256 must fail closed");

    /* 4. NaN bridge weight with valid CRC */
    memcpy(mut, raw, raw_sz);
    mph = (AsiPairingHeader *)(mut + msecs[pair_idx].offset);
    float *w0_fp = (float *)(mut + msecs[pair_idx].offset + mph->weights_offset);
    w0_fp[3] = NAN;
    msecs[pair_idx].checksum = asi_v2_crc64(mut + msecs[pair_idx].offset, (size_t)msecs[pair_idx].size);
    CHECK(write_all(tmp_neg, mut, raw_sz) == 0, "write NaN weight");
    CHECK(lila_asi_vision_open(tmp_neg, err, sizeof(err)) == NULL, "NaN bridge weight must fail closed");

    /* 5. 1-bit CRC corruption in ASI_SEC_PAIRING */
    memcpy(mut, raw, raw_sz);
    mut[msecs[pair_idx].offset + msecs[pair_idx].size - 5u] ^= 0x01u;
    CHECK(write_all(tmp_neg, mut, raw_sz) == 0, "write 1-bit flip");
    CHECK(lila_asi_vision_open(tmp_neg, err, sizeof(err)) == NULL, "CRC flip in PAIRING must fail closed");

    unlink(tmp_neg);
    printf("PASS: negative V8 fail-closed checks (state=TRAINING, val_passed=0, bad vision sha, NaN weight, CRC flip)\n");

    free(mut);
    free(raw);
    free(out2);
    free(out1);
    free(rgb);
    printf("ALL V8 C11 PAIRING & SEALER TESTS PASSED\n");
    return 0;
}
