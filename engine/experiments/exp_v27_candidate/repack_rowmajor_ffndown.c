#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "asi_v2.h"
#include "lila_asi.h"
#include "q4k.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_ffn_down_weight(const char *name)
{
    if (strncmp(name, "blk.", 4) != 0) return 0;
    const char *dot = strchr(name + 4, '.');
    if (!dot) return 0;
    return strcmp(dot, ".ffn_down.weight") == 0;
}

int main(int argc, char **argv)
{
    const char *src_v26_path = (argc > 1) ? argv[1] : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
    const char *src_trained_path = (argc > 2) ? argv[2] : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *dst_path = (argc > 3) ? argv[3] : "/tmp/lila_qwen35_08b_v27_rowmajor.asi";

    char err[256] = {0};
    AsiV2Cartridge trained = {0};
    if (asi_v2_open(src_trained_path, &trained, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "ERROR: failed to open trained cartridge %s: %s\n", src_trained_path, err);
        return 1;
    }

    FILE *fin = fopen(src_v26_path, "rb");
    if (!fin)
    {
        fprintf(stderr, "ERROR: failed to open %s\n", src_v26_path);
        asi_v2_close(&trained);
        return 1;
    }
    if (fseek(fin, 0, SEEK_END) != 0)
    {
        fprintf(stderr, "ERROR: fseek failed\n");
        fclose(fin);
        asi_v2_close(&trained);
        return 1;
    }
    long fsz_l = ftell(fin);
    if (fsz_l <= 0)
    {
        fprintf(stderr, "ERROR: invalid file size\n");
        fclose(fin);
        asi_v2_close(&trained);
        return 1;
    }
    size_t file_size = (size_t)fsz_l;
    rewind(fin);

    uint8_t *buf = (uint8_t *)malloc(file_size);
    if (!buf)
    {
        fprintf(stderr, "ERROR: OOM allocating %zu bytes\n", file_size);
        fclose(fin);
        asi_v2_close(&trained);
        return 1;
    }
    if (fread(buf, 1, file_size, fin) != file_size)
    {
        fprintf(stderr, "ERROR: short read on %s\n", src_v26_path);
        free(buf);
        fclose(fin);
        asi_v2_close(&trained);
        return 1;
    }
    fclose(fin);

    AsiV2Header *hdr = (AsiV2Header *)buf;
    if (hdr->magic != ASI_V2_MAGIC || hdr->version != ASI_V2_VERSION)
    {
        fprintf(stderr, "ERROR: invalid ASI v2 header\n");
        free(buf);
        asi_v2_close(&trained);
        return 1;
    }

    AsiV2SectionEntry *secs = (AsiV2SectionEntry *)(buf + hdr->section_table_offset);
    AsiV2SectionEntry *wsec = NULL;
    for (uint32_t i = 0; i < hdr->n_sections; ++i)
    {
        if (secs[i].type == ASI_SEC_WEIGHTS)
        {
            wsec = &secs[i];
            break;
        }
    }
    if (!wsec)
    {
        fprintf(stderr, "ERROR: ASI_SEC_WEIGHTS not found\n");
        free(buf);
        asi_v2_close(&trained);
        return 1;
    }

    uint8_t *wbase = buf + wsec->offset;
    AsiV2WeightsHeader *wh = (AsiV2WeightsHeader *)wbase;
    AsiV2TensorEntry *tensors = (AsiV2TensorEntry *)(wbase + sizeof(AsiV2WeightsHeader));
    uint8_t *wdata = wbase + wh->data_offset;

    int replaced = 0;
    for (uint32_t i = 0; i < wh->n_tensors; ++i)
    {
        AsiV2TensorEntry *te = &tensors[i];
        if (!is_ffn_down_weight(te->name)) continue;

        const AsiV2TensorEntry *src_te = asi_v2_find_tensor(&trained, te->name);
        if (!src_te)
        {
            fprintf(stderr, "ERROR: tensor %s not found in trained cartridge\n", te->name);
            free(buf);
            asi_v2_close(&trained);
            return 1;
        }
        int cols = (int)te->shape[0];
        int rows = (int)te->shape[1];
        if ((uint64_t)cols != src_te->shape[0] || (uint64_t)rows != src_te->shape[1])
        {
            fprintf(stderr, "ERROR: shape mismatch for %s\n", te->name);
            free(buf);
            asi_v2_close(&trained);
            return 1;
        }

        size_t n_rm_blk = (size_t)(cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        size_t expected_bytes = (size_t)rows * n_rm_blk * Q4_REPACK_BLOCK_SIZE;
        if (te->data_size != expected_bytes)
        {
            fprintf(stderr, "ERROR: data_size mismatch for %s (%llu vs %zu)\n",
                    te->name, (unsigned long long)te->data_size, expected_bytes);
            free(buf);
            asi_v2_close(&trained);
            return 1;
        }

        float *w_f32 = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
        if (!w_f32)
        {
            fprintf(stderr, "ERROR: OOM for w_f32\n");
            free(buf);
            asi_v2_close(&trained);
            return 1;
        }

        const uint8_t *src_data = trained.weights_data + src_te->data_offset;
        int src_repacked = (src_te->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
        int src_col_major = (src_te->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR) ? 1 : 0;
        for (int r = 0; r < rows; ++r)
        {
            lila_dequant_row_at(w_f32 + (size_t)r * (size_t)cols, src_data, r, cols, rows,
                                src_te->quant_type, src_repacked, src_col_major);
        }

        uint8_t *dst_data = wdata + te->data_size * 0 + te->data_offset;
        if (lila_asi_requant_q4_repack(w_f32, rows, cols, 0 /* row-major */, 2, dst_data) != 0)
        {
            fprintf(stderr, "ERROR: lila_asi_requant_q4_repack failed for %s\n", te->name);
            free(w_f32);
            free(buf);
            asi_v2_close(&trained);
            return 1;
        }
        free(w_f32);

        te->quant_type = ASI_QUANT_Q4_REPACK;
        te->layout_flags = (te->layout_flags & ~ASI_TENSOR_LAYOUT_COL_MAJOR) | ASI_TENSOR_LAYOUT_ROW_MAJOR;
        replaced++;
    }

    wsec->checksum = asi_v2_crc64(wbase, (size_t)wsec->size);

    FILE *fout = fopen(dst_path, "wb");
    if (!fout)
    {
        fprintf(stderr, "ERROR: failed to open %s for writing\n", dst_path);
        free(buf);
        asi_v2_close(&trained);
        return 1;
    }
    if (fwrite(buf, 1, file_size, fout) != file_size)
    {
        fprintf(stderr, "ERROR: short write to %s\n", dst_path);
        fclose(fout);
        free(buf);
        asi_v2_close(&trained);
        return 1;
    }
    fclose(fout);
    free(buf);
    asi_v2_close(&trained);

    AsiV2Cartridge verify = {0};
    if (asi_v2_open(dst_path, &verify, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "ERROR: verification asi_v2_open(%s) failed: %s\n", dst_path, err);
        return 1;
    }
    asi_v2_close(&verify);

    printf("repack_rowmajor_ffndown: replaced %d ffn_down tensors -> %s (CRC-64 verified)\n",
           replaced, dst_path);
    return (replaced == 24) ? 0 : 1;
}
