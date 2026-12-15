#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/asi_vision.h"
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

static int read_entire_file(const char *path, uint8_t **out_buf, size_t *out_sz)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -1; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out_buf = buf;
    *out_sz = (size_t)sz;
    return 0;
}

static int write_entire_file(const char *path, const uint8_t *buf, size_t sz)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t nw = fwrite(buf, 1, sz, f);
    fclose(f);
    return (nw == sz) ? 0 : -1;
}

static void make_synthetic_rgb(uint8_t *rgb, uint32_t w, uint32_t h)
{
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * 3u;
            uint8_t r = (uint8_t)((x * 255u) / (w > 1u ? w - 1u : 1u));
            uint8_t g = (uint8_t)((y * 255u) / (h > 1u ? h - 1u : 1u));
            uint8_t b = (uint8_t)(((x < w / 2u) ^ (y < h / 2u)) ? 210u : 45u);
            rgb[idx + 0] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
}

static int test_negative_containers(const char *real_asiv_path)
{
    uint8_t *orig = NULL;
    size_t orig_sz = 0;
    CHECK(read_entire_file(real_asiv_path, &orig, &orig_sz) == 0, "read real .asiv for negative tests");
    CHECK(orig_sz > 4096u, "real .asiv too small");

    char err[256];
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_asi_vision_neg_%d.asiv", (int)getpid());

    /* 1. Truncated file */
    CHECK(write_entire_file(tmp_path, orig, orig_sz / 2u) == 0, "write truncated tmp");
    LilaAsiVisionModel *vm = lila_asi_vision_open(tmp_path, err, sizeof(err));
    CHECK(vm == NULL, "truncated .asiv must fail closed");

    /* 2. 1-bit CRC-64 corruption inside ASI_SEC_VISION with LILA_ASI_VERIFY_CRC=1 */
    uint8_t *mut = (uint8_t *)malloc(orig_sz);
    CHECK(mut != NULL, "alloc mut buffer");
    memcpy(mut, orig, orig_sz);
    const AsiV2Header *hdr = (const AsiV2Header *)mut;
    const AsiV2SectionEntry *secs = (const AsiV2SectionEntry *)(mut + hdr->section_table_offset);
    int vis_idx = -1;
    for (uint32_t i = 0; i < hdr->n_sections; i++) {
        if (secs[i].type == ASI_SEC_VISION) {
            vis_idx = (int)i;
            break;
        }
    }
    CHECK(vis_idx >= 0, "find ASI_SEC_VISION in real .asiv");
    size_t vis_off = (size_t)secs[vis_idx].offset;
    size_t vis_sz = (size_t)secs[vis_idx].size;
    CHECK(vis_off + vis_sz <= orig_sz && vis_sz > sizeof(AsiV2VisionHeader) + 64u, "valid vision section range");

    mut[vis_off + vis_sz - 17u] ^= 0x01u;
    CHECK(write_entire_file(tmp_path, mut, orig_sz) == 0, "write 1-bit flipped tmp");
    vm = lila_asi_vision_open(tmp_path, err, sizeof(err));
    CHECK(vm == NULL, "1-bit corrupted .asiv must fail CRC verification");

    /* 3. Wrong ASIV_FORMAT_VERSION (2) with recomputed valid CRC-64 */
    memcpy(mut, orig, orig_sz);
    AsiV2VisionHeader *vh = (AsiV2VisionHeader *)(mut + vis_off);
    vh->format_version = 2u;
    AsiV2SectionEntry *mut_secs = (AsiV2SectionEntry *)(mut + hdr->section_table_offset);
    mut_secs[vis_idx].checksum = asi_v2_crc64(mut + vis_off, vis_sz);
    CHECK(write_entire_file(tmp_path, mut, orig_sz) == 0, "write wrong-version tmp");
    vm = lila_asi_vision_open(tmp_path, err, sizeof(err));
    CHECK(vm == NULL, "wrong ASIV_FORMAT_VERSION must fail closed");

    /* 4. Corrupted ASI_SEC_VISION size (< sizeof(AsiV2VisionHeader)) */
    memcpy(mut, orig, orig_sz);
    mut_secs[vis_idx].size = 32u;
    mut_secs[vis_idx].checksum = asi_v2_crc64(mut + vis_off, 32u);
    CHECK(write_entire_file(tmp_path, mut, orig_sz) == 0, "write corrupted section size tmp");
    vm = lila_asi_vision_open(tmp_path, err, sizeof(err));
    CHECK(vm == NULL, "corrupted ASI_SEC_VISION size must fail closed");

    unlink(tmp_path);
    free(mut);
    free(orig);
    printf("PASS: negative container tests (truncated, 1-bit CRC flip, version=2, bad section size)\n");
    return 0;
}

static int test_coord_roundtrip(void)
{
    struct {
        uint32_t src_w, src_h;
        uint32_t cx, cy, cw, ch;
        uint32_t dst_w, dst_h;
        float rot_deg;
    } cases[] = {
        {1280, 720, 0, 0, 1280, 720, 640, 360, 0.0f},
        {1920, 1080, 100, 200, 800, 600, 400, 300, 0.0f},
        {800, 600, 50, 40, 400, 300, 300, 400, 90.0f},
        {800, 600, 50, 40, 400, 300, 400, 300, 180.0f},
        {800, 600, 50, 40, 400, 300, 300, 400, 270.0f},
    };
    const double pi = 3.14159265358979323846;

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        AsiCoordTransform xf;
        memset(&xf, 0, sizeof(xf));
        xf.src_width = cases[i].src_w;
        xf.src_height = cases[i].src_h;
        xf.crop_x = cases[i].cx;
        xf.crop_y = cases[i].cy;
        xf.crop_w = cases[i].cw;
        xf.crop_h = cases[i].ch;
        xf.dst_width = cases[i].dst_w;
        xf.dst_height = cases[i].dst_h;
        xf.rotation_deg = cases[i].rot_deg;

        double rad = (double)cases[i].rot_deg * (pi / 180.0);
        double cr = cos(rad);
        double sr = sin(rad);
        double rot_w = (double)cases[i].cw * fabs(cr) + (double)cases[i].ch * fabs(sr);
        double rot_h = (double)cases[i].cw * fabs(sr) + (double)cases[i].ch * fabs(cr);

        float pts[3][2] = {
            {(float)cases[i].cx + 12.5f, (float)cases[i].cy + 27.25f},
            {(float)cases[i].cx + (float)cases[i].cw * 0.5f, (float)cases[i].cy + (float)cases[i].ch * 0.5f},
            {(float)cases[i].cx + (float)cases[i].cw - 19.75f, (float)cases[i].cy + (float)cases[i].ch - 33.5f},
        };
        for (int p = 0; p < 3; p++) {
            double dx = (double)pts[p][0] - ((double)cases[i].cx + (double)cases[i].cw * 0.5);
            double dy = (double)pts[p][1] - ((double)cases[i].cy + (double)cases[i].ch * 0.5);
            double du = dx * cr - dy * sr;
            double dv = dx * sr + dy * cr;
            float dst_x = (float)((du + rot_w * 0.5) * ((double)cases[i].dst_w / rot_w));
            float dst_y = (float)((dv + rot_h * 0.5) * ((double)cases[i].dst_h / rot_h));

            float rec_x = 0.0f, rec_y = 0.0f;
            asi_coord_map_to_source(&xf, dst_x, dst_y, &rec_x, &rec_y);
            float err_x = fabsf(rec_x - pts[p][0]);
            float err_y = fabsf(rec_y - pts[p][1]);
            if (err_x >= 1e-4f || err_y >= 1e-4f) {
                fprintf(stderr, "FAIL coord case %zu pt %d rot=%.1f: got (%.6f, %.6f) expected (%.6f, %.6f)\n",
                        i, p, cases[i].rot_deg, rec_x, rec_y, pts[p][0], pts[p][1]);
                return 1;
            }
        }
    }
    printf("PASS: asi_coord_map_to_source round-trip (< 1e-4 px across resize/crop/90/180/270 rot)\n");
    return 0;
}

typedef struct {
    volatile int cancel_flag;
    int hooks_seen;
} CancelCtx;

static void cancel_stage_hook(const char *stage_name,
                              const float *data,
                              size_t n_floats,
                              void *user_data)
{
    (void)data;
    (void)n_floats;
    CancelCtx *c = (CancelCtx *)user_data;
    c->hooks_seen++;
    if (strcmp(stage_name, "blk_2") == 0) {
        c->cancel_flag = 1;
    }
}

int main(int argc, char **argv)
{
    const char *asiv_path = (argc > 1)
        ? argv[1]
        : "/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv";

    CHECK(setenv("LILA_ASI_VERIFY_CRC", "1", 1) == 0, "setenv LILA_ASI_VERIFY_CRC=1");

    char err[256] = {0};
    LilaAsiVisionModel *vm = lila_asi_vision_open(asiv_path, err, sizeof(err));
    CHECK(vm != NULL, err[0] ? err : "lila_asi_vision_open failed");

    AsiV2VisionHeader vhdr;
    CHECK(lila_asi_vision_info(vm, &vhdr) == 0, "lila_asi_vision_info failed");
    CHECK(memcmp(vhdr.magic, ASIV_MAGIC, 8) == 0, "ASIV magic mismatch");
    CHECK(vhdr.format_version == ASIV_FORMAT_VERSION, "ASIV format_version mismatch");
    CHECK(vhdr.adapter_id == ASI_VISION_ADAPTER_QWEN3VL_VIT, "adapter_id mismatch");
    CHECK(vhdr.patch_size == 16u && vhdr.spatial_merge_size == 2u, "patch/merge size mismatch");
    CHECK(vhdr.hidden_size == 768u && vhdr.n_heads == 12u && vhdr.n_layers == 12u && vhdr.projection_dim == 1024u,
          "Qwen3.5-0.8B vision geometry mismatch");

    /* Check compat passes for matching LLM and fails closed for mismatched ones */
    AsiV2ModelConfig llm_ok;
    memset(&llm_ok, 0, sizeof(llm_ok));
    llm_ok.arch_id = ASI_ARCH_HYBRID_QWEN35;
    llm_ok.hidden_size = 1024u;
    CHECK(lila_asi_vision_check_compat(vm, &llm_ok, err, sizeof(err)) == 0, "compat should pass for Qwen3.5 1024");

    AsiV2ModelConfig llm_bad_dim = llm_ok;
    llm_bad_dim.hidden_size = 512u;
    CHECK(lila_asi_vision_check_compat(vm, &llm_bad_dim, err, sizeof(err)) < 0, "compat must fail for hidden_size=512");

    AsiV2ModelConfig llm_bad_arch = llm_ok;
    llm_bad_arch.arch_id = ASI_ARCH_DENSE_LLAMA;
    CHECK(lila_asi_vision_check_compat(vm, &llm_bad_arch, err, sizeof(err)) < 0, "compat must fail for DENSE_LLAMA");

    /* Plan grid for 224x224 */
    AsiVisionPlan plan;
    memset(&plan, 0, sizeof(plan));
    CHECK(lila_asi_vision_plan_grid(vm, 224u, 224u, 56u * 56u, 448u * 448u, &plan) == 0, "plan_grid failed");
    CHECK(plan.resized_w == 224u && plan.resized_h == 224u, "224x224 resized dimensions mismatch");
    CHECK(plan.grid_thw[0] == 1u && plan.grid_thw[1] == 7u && plan.grid_thw[2] == 7u, "224x224 grid_thw mismatch");
    CHECK(plan.n_patches == 196u && plan.n_tokens == 49u, "224x224 n_patches/n_tokens mismatch");

    /* Negative tests + coord tests */
    if (test_negative_containers(asiv_path) != 0) { lila_asi_vision_close(vm); return 1; }
    if (test_coord_roundtrip() != 0) { lila_asi_vision_close(vm); return 1; }

    /* Encode synthetic 224x224 with 1T vs 2T determinism */
    uint8_t *rgb = (uint8_t *)malloc(224u * 224u * 3u);
    CHECK(rgb != NULL, "alloc rgb");
    make_synthetic_rgb(rgb, 224u, 224u);

    AsiImageView iv;
    memset(&iv, 0, sizeof(iv));
    iv.rgb_u8 = rgb;
    iv.width = 224u;
    iv.height = 224u;
    iv.stride_bytes = 224u * 3u;

    size_t n_floats = (size_t)plan.n_tokens * vhdr.projection_dim;
    float *out1 = (float *)calloc(n_floats, sizeof(float));
    float *out2 = (float *)calloc(n_floats, sizeof(float));
    CHECK(out1 && out2, "alloc outputs");

    uint32_t thw1[3] = {0}, thw2[3] = {0};
    uint32_t ntok1 = 0, ntok2 = 0;
    AsiCoordTransform xf1;
    memset(&xf1, 0, sizeof(xf1));

    CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u, NULL,
                                     out1, n_floats, thw1, &ntok1, &xf1, NULL, NULL) == 0,
          "encode_rgb 1T failed");
    CHECK(ntok1 == 49u && thw1[0] == 1u && thw1[1] == 7u && thw1[2] == 7u, "encode_rgb 1T grid mismatch");

    CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 2u, NULL,
                                     out2, n_floats, thw2, &ntok2, NULL, NULL, NULL) == 0,
          "encode_rgb 2T failed");
    CHECK(ntok2 == 49u && memcmp(thw1, thw2, sizeof(thw1)) == 0, "encode_rgb 2T grid mismatch");

    float max_diff = 0.0f;
    for (size_t i = 0; i < n_floats; i++) {
        float d = fabsf(out1[i] - out2[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("PASS: 1T vs 2T determinism max_abs_diff = %.8e (n_tokens=%u)\n", max_diff, ntok1);
    CHECK(max_diff <= 1e-6f, "1T vs 2T max_abs_diff exceeded 1e-6");

    /* Mid-encode cancellation */
    CancelCtx cctx = {0, 0};
    int cancel_rc = lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u,
                                               &cctx.cancel_flag, out2, n_floats,
                                               thw2, &ntok2, NULL, cancel_stage_hook, &cctx);
    CHECK(cancel_rc == -2, "mid-encode cancellation must return -2");
    printf("PASS: mid-encode cancellation returned -2 cleanly (hooks_seen=%d)\n", cctx.hooks_seen);

    /* Pre-cancelled flag */
    volatile int pre_cancel = 1;
    CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u,
                                     &pre_cancel, out2, n_floats,
                                     thw2, &ntok2, NULL, NULL, NULL) == -2,
          "pre-cancelled encode must return -2");

    /* Evict and re-encode + close */
    CHECK(lila_asi_vision_evict(vm) == 0, "lila_asi_vision_evict failed");
    CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u,
                                     NULL, out2, n_floats, thw2, &ntok2, NULL, NULL, NULL) == 0,
          "re-encode after evict failed");

    free(out2);
    free(out1);
    free(rgb);
    lila_asi_vision_close(vm);
    printf("ALL C11 VISION LIFECYCLE & SANITIZER TESTS PASSED\n");
    return 0;
}
