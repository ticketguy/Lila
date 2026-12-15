#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../asi/asi_vision.h"
#include "../asi/asi_kernels.h"
#include "../asi/asi_graph.h"
#include "../asi/asi_v2.h"
#include "../runtime/q4k.h"

#include <math.h>
#include <stdatomic.h>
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

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void make_synthetic_rgb(uint8_t *rgb, uint32_t w, uint32_t h)
{
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * 3u;
            rgb[idx + 0] = (uint8_t)((x * 255u) / (w > 1u ? w - 1u : 1u));
            rgb[idx + 1] = (uint8_t)((y * 255u) / (h > 1u ? h - 1u : 1u));
            rgb[idx + 2] = (uint8_t)(((x < w / 2u) ^ (y < h / 2u)) ? 210u : 45u);
        }
    }
}

typedef struct {
    atomic_int *hits;
    int idx;
} JobArg;

static void job_inc_fn(void *arg)
{
    JobArg *ja = (JobArg *)arg;
    atomic_fetch_add_explicit(&ja->hits[ja->idx], 1, memory_order_relaxed);
}

static int test_asi_kernels_unit(void)
{
    AsiKernelCtx kctx;
    CHECK(asi_kernel_ctx_init(&kctx, NULL, 2u, NULL) == 0, "asi_kernel_ctx_init");

    /* 1. Multi-job concurrent execution */
    atomic_int hits[8];
    JobArg jargs[8];
    AsiKernelJob jobs[8];
    for (int i = 0; i < 8; i++) {
        atomic_init(&hits[i], 0);
        jargs[i].hits = hits;
        jargs[i].idx = i;
        jobs[i].fn = job_inc_fn;
        jobs[i].arg = &jargs[i];
    }
    asi_kernel_run_jobs(&kctx, jobs, 8u);
    for (int i = 0; i < 8; i++) {
        CHECK(atomic_load(&hits[i]) == 1, "each parallel job must run once");
    }

    /* 2. F32 Linear + fused GELU_TANH + fused residual vs scalar ref */
    const uint32_t M = 9u, N = 13u, K = 64u;
    float x[9 * 64], w_f32[13 * 64], bias[13], res[9 * 13], out_k[9 * 13], out_ref[9 * 13];
    for (uint32_t i = 0; i < M * K; i++) x[i] = sinf((float)i * 0.17f) * 0.5f;
    for (uint32_t i = 0; i < N * K; i++) w_f32[i] = cosf((float)i * 0.11f) * 0.25f;
    for (uint32_t i = 0; i < N; i++) bias[i] = -0.1f + 0.03f * (float)i;
    for (uint32_t i = 0; i < M * N; i++) res[i] = 0.05f * (float)(i % 7u);

    CHECK(asi_k_linear_quant_bias(&kctx, (const uint8_t *)w_f32, 0u, bias, x,
                                  M, N, K, ASI_ACT_GELU_TANH, res, out_k) == 0,
          "f32 linear kernel failed");
    const float k_gelu = 0.7978845608028654f;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            float acc = bias[n];
            for (uint32_t k = 0; k < K; k++) acc += x[m * K + k] * w_f32[n * K + k];
            float g = 0.5f * acc * (1.0f + tanhf(k_gelu * (acc + 0.044715f * acc * acc * acc)));
            out_ref[m * N + n] = res[m * N + n] + g;
        }
    }
    CHECK(max_abs_diff(out_k, out_ref, M * N) <= 1e-5f, "f32 linear fused gelu+res mismatch");

    /* 3. Q8_0 4-row AVX2 kernel vs scalar lila_quant_dot_fp32 */
    uint8_t w_q8[13 * 2 * Q8_0_BLOCK_SIZE];
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t b = 0; b < 2u; b++) {
            uint8_t *blk = w_q8 + ((size_t)n * 2u + b) * Q8_0_BLOCK_SIZE;
            uint16_t d_fp16 = fp32_to_fp16(0.02f * (float)(1u + (n + b) % 5u));
            memcpy(blk, &d_fp16, sizeof(d_fp16));
            int8_t *qs = (int8_t *)(blk + 2u);
            for (int j = 0; j < 32; j++) qs[j] = (int8_t)(((int)(n * 7u + b * 3u + (uint32_t)j * 11u) % 200) - 100);
        }
    }
    CHECK(asi_k_linear_quant_bias(&kctx, w_q8, 8u, bias, x,
                                  M, N, K, ASI_ACT_NONE, NULL, out_k) == 0,
          "q8_0 linear kernel failed");
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            const uint8_t *row = w_q8 + (size_t)n * 2u * Q8_0_BLOCK_SIZE;
            out_ref[m * N + n] = lila_quant_dot_fp32(row, x + m * K, (int)K, 8u, 0) + bias[n];
        }
    }
    CHECK(max_abs_diff(out_k, out_ref, M * N) <= 1e-5f, "q8_0 4-row AVX2 kernel mismatch");

    /* 4. LayerNorm, RMSNorm, and Depthwise Conv2D */
    float norm_w[64], norm_b[64], ln_out[9 * 64], rms_out[9 * 64];
    for (uint32_t i = 0; i < 64u; i++) { norm_w[i] = 1.0f; norm_b[i] = 0.0f; }
    asi_k_layernorm(&kctx, x, norm_w, norm_b, M, K, 1e-6f, ln_out);
    asi_k_rmsnorm(&kctx, x, norm_w, M, K, 1e-6f, rms_out);
    CHECK(isfinite(ln_out[0]) && isfinite(rms_out[0]), "norm outputs finite");

    float cin[2 * 4 * 4], dw[2 * 1 * 3 * 3], cb[2] = {0.5f, -0.5f}, cout[2 * 4 * 4];
    for (int i = 0; i < 32; i++) cin[i] = (float)(i + 1) * 0.1f;
    for (int i = 0; i < 18; i++) dw[i] = (i % 9 == 4) ? 1.0f : 0.0f;
    CHECK(asi_k_conv2d_f32(&kctx, cin, dw, cb, 2u, 4u, 4u, 2u, 3u, 3u, 1u, 1u, 1u, 1u, 2u, cout) == 0,
          "depthwise conv2d failed");
    for (int i = 0; i < 16; i++) {
        CHECK(fabsf(cout[i] - (cin[i] + 0.5f)) < 1e-5f, "depthwise conv ch0 mismatch");
        CHECK(fabsf(cout[16 + i] - (cin[16 + i] - 0.5f)) < 1e-5f, "depthwise conv ch1 mismatch");
    }

    asi_kernel_ctx_destroy(&kctx);
    printf("PASS: asi_kernels micro-kernels (parallel jobs, F32 fused, Q8_0 4-row AVX2, LN/RMS, DW Conv2D)\n");
    return 0;
}

static int read_file_all(const char *path, uint8_t **out_buf, size_t *out_sz)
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

static int write_file_all(const char *path, const uint8_t *buf, size_t sz)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t nw = fwrite(buf, 1, sz, f);
    fclose(f);
    return (nw == sz) ? 0 : -1;
}

int main(int argc, char **argv)
{
    const char *asiv_path = (argc > 1)
        ? argv[1]
        : "/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv";

    if (test_asi_kernels_unit() != 0) return 1;

    char err[256] = {0};
    LilaAsiVisionModel *vm = lila_asi_vision_open(asiv_path, err, sizeof(err));
    CHECK(vm != NULL, err[0] ? err : "open .asiv failed");
    CHECK(lila_asi_vision_has_graph(vm) == 1, "regenerated .asiv must carry ASI_SEC_GRAPH");

    AsiV2VisionHeader vh;
    CHECK(lila_asi_vision_info(vm, &vh) == 0, "vision info failed");

    /* 1. Dual-path equivalence: EXEC_FAST vs EXEC_GRAPH across 224x224 & 173x211, 1T & 2T */
    uint32_t test_dims[2][2] = {{224u, 224u}, {173u, 211u}};
    for (int tc = 0; tc < 2; tc++) {
        uint32_t w = test_dims[tc][0], h = test_dims[tc][1];
        AsiVisionPlan plan;
        CHECK(lila_asi_vision_plan_grid(vm, w, h, 56u * 56u, 448u * 448u, &plan) == 0, "plan_grid failed");
        uint8_t *rgb = (uint8_t *)malloc((size_t)w * h * 3u);
        size_t nf = (size_t)plan.n_tokens * vh.projection_dim;
        float *out_fast_1t = (float *)calloc(nf, sizeof(float));
        float *out_fast_2t = (float *)calloc(nf, sizeof(float));
        float *out_graph_1t = (float *)calloc(nf, sizeof(float));
        float *out_graph_2t = (float *)calloc(nf, sizeof(float));
        CHECK(rgb && out_fast_1t && out_fast_2t && out_graph_1t && out_graph_2t, "alloc buffers");
        make_synthetic_rgb(rgb, w, h);
        AsiImageView iv;
        memset(&iv, 0, sizeof(iv));
        iv.rgb_u8 = rgb; iv.width = w; iv.height = h; iv.stride_bytes = w * 3u;
        uint32_t thw_f[3] = {0}, thw_g[3] = {0}, nt_f = 0, nt_g = 0;

        CHECK(lila_asi_vision_set_exec_mode(vm, ASI_VISION_EXEC_FAST) == 0, "set EXEC_FAST");
        CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u, NULL,
                                         out_fast_1t, nf, thw_f, &nt_f, NULL, NULL, NULL) == 0, "fast 1T");
        CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 2u, NULL,
                                         out_fast_2t, nf, thw_f, &nt_f, NULL, NULL, NULL) == 0, "fast 2T");

        CHECK(lila_asi_vision_set_exec_mode(vm, ASI_VISION_EXEC_GRAPH) == 0, "set EXEC_GRAPH");
        CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 1u, NULL,
                                         out_graph_1t, nf, thw_g, &nt_g, NULL, NULL, NULL) == 0, "graph 1T");
        CHECK(lila_asi_vision_encode_rgb(vm, &iv, 56u * 56u, 448u * 448u, 2u, NULL,
                                         out_graph_2t, nf, thw_g, &nt_g, NULL, NULL, NULL) == 0, "graph 2T");

        CHECK(nt_f == nt_g && memcmp(thw_f, thw_g, sizeof(thw_f)) == 0, "grid mismatch fast vs graph");
        float d_f_det = max_abs_diff(out_fast_1t, out_fast_2t, nf);
        float d_g_det = max_abs_diff(out_graph_1t, out_graph_2t, nf);
        float d_fg    = max_abs_diff(out_fast_2t, out_graph_2t, nf);
        printf("PASS [%ux%u]: fast_1T_vs_2T=%.2e graph_1T_vs_2T=%.2e FAST_vs_GRAPH=%.2e\n",
               w, h, d_f_det, d_g_det, d_fg);
        CHECK(d_f_det == 0.0f && d_g_det == 0.0f, "1T vs 2T must be bitwise deterministic");
        CHECK(d_fg <= 1e-5f, "EXEC_FAST vs EXEC_GRAPH exceeded 1e-5");

        free(out_graph_2t); free(out_graph_1t); free(out_fast_2t); free(out_fast_1t); free(rgb);
    }

    /* 2. Adapter-less Pure-Graph proof (adapter_id = 0) + Corrupted Graph fail-closed tests */
    uint8_t *orig = NULL;
    size_t orig_sz = 0;
    CHECK(read_file_all(asiv_path, &orig, &orig_sz) == 0, "read .asiv bytes");
    uint8_t *mut = (uint8_t *)malloc(orig_sz);
    CHECK(mut != NULL, "alloc mut");
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_v7_graph_%d.asiv", (int)getpid());

    AsiV2Header *fh = (AsiV2Header *)mut;
    memcpy(mut, orig, orig_sz);
    AsiV2SectionEntry *secs = (AsiV2SectionEntry *)(mut + fh->section_table_offset);
    int vis_idx = -1, grp_idx = -1;
    for (uint32_t i = 0; i < fh->n_sections; i++) {
        if (secs[i].type == ASI_SEC_VISION) vis_idx = (int)i;
        else if (secs[i].type == ASI_SEC_GRAPH) grp_idx = (int)i;
    }
    CHECK(vis_idx >= 0 && grp_idx >= 0, "find VISION and GRAPH sections");

    /* 2a. Zero out adapter_id -> must open and run purely via Universal Graph Engine */
    AsiV2VisionHeader *mvh = (AsiV2VisionHeader *)(mut + secs[vis_idx].offset);
    mvh->adapter_id = 0u;
    secs[vis_idx].checksum = asi_v2_crc64(mut + secs[vis_idx].offset, (size_t)secs[vis_idx].size);
    CHECK(write_file_all(tmp_path, mut, orig_sz) == 0, "write adapter_id=0 .asiv");

    LilaAsiVisionModel *vm_pure = lila_asi_vision_open(tmp_path, err, sizeof(err));
    CHECK(vm_pure != NULL, err[0] ? err : "adapter_id=0 pure-graph .asiv must open");
    CHECK(lila_asi_vision_has_graph(vm_pure) == 1, "pure-graph model must have graph");
    CHECK(lila_asi_vision_set_exec_mode(vm_pure, ASI_VISION_EXEC_FAST) < 0,
          "adapter_id=0 model must reject EXEC_FAST");

    uint8_t *rgb224 = (uint8_t *)malloc(224u * 224u * 3u);
    float *out_ref224 = (float *)calloc(49u * vh.projection_dim, sizeof(float));
    float *out_pure224 = (float *)calloc(49u * vh.projection_dim, sizeof(float));
    CHECK(rgb224 && out_ref224 && out_pure224, "alloc 224 buffers");
    make_synthetic_rgb(rgb224, 224u, 224u);
    AsiImageView iv224;
    memset(&iv224, 0, sizeof(iv224));
    iv224.rgb_u8 = rgb224; iv224.width = 224u; iv224.height = 224u; iv224.stride_bytes = 224u * 3u;

    CHECK(lila_asi_vision_set_exec_mode(vm, ASI_VISION_EXEC_FAST) == 0, "set fast on orig");
    CHECK(lila_asi_vision_encode_rgb(vm, &iv224, 56u * 56u, 448u * 448u, 2u, NULL,
                                     out_ref224, 49u * vh.projection_dim, NULL, NULL, NULL, NULL, NULL) == 0,
          "ref fast encode");
    CHECK(lila_asi_vision_encode_rgb(vm_pure, &iv224, 56u * 56u, 448u * 448u, 2u, NULL,
                                     out_pure224, 49u * vh.projection_dim, NULL, NULL, NULL, NULL, NULL) == 0,
          "adapter_id=0 pure-graph encode");
    float d_pure = max_abs_diff(out_ref224, out_pure224, 49u * vh.projection_dim);
    printf("PASS: adapter_id=0 Pure Universal Graph Engine matched EXEC_FAST diff=%.2e\n", d_pure);
    CHECK(d_pure <= 1e-5f, "pure graph diff > 1e-5");
    lila_asi_vision_close(vm_pure);

    /* 2b. Corrupted op_code = 9999 with valid CRC -> fail closed */
    memcpy(mut, orig, orig_sz);
    AsiGraphNode *gn0 = (AsiGraphNode *)(mut + secs[grp_idx].offset + sizeof(AsiGraphHeader));
    gn0->op_code = 9999u;
    secs[grp_idx].checksum = asi_v2_crc64(mut + secs[grp_idx].offset, (size_t)secs[grp_idx].size);
    CHECK(write_file_all(tmp_path, mut, orig_sz) == 0, "write bad op_code");
    CHECK(lila_asi_vision_open(tmp_path, err, sizeof(err)) == NULL, "unsupported op_code must fail closed");

    /* 2c. Out-of-bounds weight_idx = 9999 with valid CRC -> fail closed */
    memcpy(mut, orig, orig_sz);
    AsiGraphNode *gn2 = (AsiGraphNode *)(mut + secs[grp_idx].offset + sizeof(AsiGraphHeader) + 2u * sizeof(AsiGraphNode));
    gn2->weight_idx[0] = 9999;
    secs[grp_idx].checksum = asi_v2_crc64(mut + secs[grp_idx].offset, (size_t)secs[grp_idx].size);
    CHECK(write_file_all(tmp_path, mut, orig_sz) == 0, "write bad weight_idx");
    CHECK(lila_asi_vision_open(tmp_path, err, sizeof(err)) == NULL, "OOB weight_idx must fail closed");
    unlink(tmp_path);
    printf("PASS: corrupted graph fail-closed checks (op_code=9999, weight_idx=9999)\n");

#if !defined(__SANITIZE_ADDRESS__)
    /* 3. Broadwell Local PC Latency Benchmark (-O3) + Per-Kernel Breakdown */
    uint32_t bench_sizes[3] = {224u, 320u, 448u};
    const char *fq8 = getenv("LILA_ASI_VISION_FAST_Q8");
    printf("\n--- Local PC Broadwell Vision Latency Benchmark (mode=%s) ---\n",
           (fq8 && fq8[0] == '1') ? "FAST_Q8=1 (Q8_0xQ8_0)" : "EXACT (L2-blocked Q8_0xFP32 6x2)");
    for (int bi = 0; bi < 3; bi++) {
        uint32_t s = bench_sizes[bi];
        AsiVisionPlan bp;
        CHECK(lila_asi_vision_plan_grid(vm, s, s, 56u * 56u, 448u * 448u, &bp) == 0, "bench plan");
        uint8_t *brgb = (uint8_t *)malloc((size_t)s * s * 3u);
        float *bout = (float *)calloc((size_t)bp.n_tokens * vh.projection_dim, sizeof(float));
        make_synthetic_rgb(brgb, s, s);
        AsiImageView biv;
        memset(&biv, 0, sizeof(biv));
        biv.rgb_u8 = brgb; biv.width = s; biv.height = s; biv.stride_bytes = s * 3u;

        double t_f1, t_f2, t_g2;
        lila_asi_vision_set_exec_mode(vm, ASI_VISION_EXEC_FAST);
        lila_asi_vision_profile_enable(0);
        uint64_t t0 = asi_monotonic_ns();
        CHECK(lila_asi_vision_encode_rgb(vm, &biv, 56u * 56u, 448u * 448u, 1u, NULL,
                                         bout, (size_t)bp.n_tokens * vh.projection_dim,
                                         NULL, NULL, NULL, NULL, NULL) == 0, "bench f1");
        t_f1 = (double)(asi_monotonic_ns() - t0) * 1e-6;

        lila_asi_vision_profile_reset();
        lila_asi_vision_profile_enable(1);
        t0 = asi_monotonic_ns();
        CHECK(lila_asi_vision_encode_rgb(vm, &biv, 56u * 56u, 448u * 448u, 2u, NULL,
                                         bout, (size_t)bp.n_tokens * vh.projection_dim,
                                         NULL, NULL, NULL, NULL, NULL) == 0, "bench f2");
        t_f2 = (double)(asi_monotonic_ns() - t0) * 1e-6;
        lila_asi_vision_profile_enable(0);
        AsiVisionProfile prof;
        lila_asi_vision_profile_get(&prof);

        lila_asi_vision_set_exec_mode(vm, ASI_VISION_EXEC_GRAPH);
        t0 = asi_monotonic_ns();
        CHECK(lila_asi_vision_encode_rgb(vm, &biv, 56u * 56u, 448u * 448u, 2u, NULL,
                                         bout, (size_t)bp.n_tokens * vh.projection_dim,
                                         NULL, NULL, NULL, NULL, NULL) == 0, "bench g2");
        t_g2 = (double)(asi_monotonic_ns() - t0) * 1e-6;

        printf("  %ux%u (patches=%u tokens=%u): FAST 1T=%.1f ms | FAST 2T=%.1f ms | GRAPH 2T=%.1f ms\n",
               s, s, bp.n_patches, bp.n_tokens, t_f1, t_f2, t_g2);
        printf("    breakdown (2T): patch=%.1f ms | layernorm=%.1f ms | linear_q8=%.1f ms | rope=%.1f ms | sdpa=%.1f ms | merger=%.1f ms\n",
               (double)prof.patch_ns * 1e-6,
               (double)prof.layernorm_ns * 1e-6,
               (double)prof.linear_q8_ns * 1e-6,
               (double)prof.rope_ns * 1e-6,
               (double)prof.sdpa_ns * 1e-6,
               (double)prof.merger_ns * 1e-6);
        free(bout);
        free(brgb);
    }
#endif

    free(out_pure224);
    free(out_ref224);
    free(rgb224);
    free(mut);
    free(orig);
    lila_asi_vision_close(vm);
    printf("ALL V7 ASI_KERNELS & UNIVERSAL GRAPH ENGINE TESTS PASSED\n");
    return 0;
}
