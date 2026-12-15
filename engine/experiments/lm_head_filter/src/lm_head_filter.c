#include "lila_lm_head_filter.h"
#include "q4k.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct LilaLhfIndex {
    LilaLhfSketchKind kind;
    uint32_t vocab_size;
    uint32_t hidden_size;
    size_t sketch_bytes_per_row;
    size_t total_sketch_bytes;
    size_t exact_q6k_bytes;
    uint8_t *sketch_data; /* 64-byte aligned packed coarse codes */
    uint16_t *row_scales; /* 64-byte aligned fp16 scale per row */
};

uint32_t lila_lhf_abi_version(void) { return 1u; }

static void *lhf_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0) size = alignment;
    size_t padded = (size + alignment - 1u) & ~(alignment - 1u);
#if defined(_WIN32)
    return _aligned_malloc(padded, alignment);
#else
    return aligned_alloc(alignment, padded);
#endif
}

static void lhf_aligned_free(void *ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

LilaLhfIndex *lila_lhf_build_q6k(LilaLhfSketchKind kind,
                                 const uint8_t *q6k_weights,
                                 uint32_t vocab_size,
                                 uint32_t hidden_size,
                                 const float *output_norm) {
    if (!q6k_weights || vocab_size == 0 || hidden_size == 0 || (hidden_size % 256u) != 0u) {
        return NULL;
    }
    if (hidden_size != 1024u) {
        /* Prototype targets Qwen3.5-0.8B hidden_size = 1024 (4 Q6_K super-blocks). */
        return NULL;
    }

    size_t code_bytes = 0;
    switch (kind) {
        case LILA_LHF_SKETCH_SUBBLOCK64: code_bytes = 64u; break;
        case LILA_LHF_SKETCH_GROUP128:   code_bytes = 128u; break;
        case LILA_LHF_SKETCH_1BIT_512:   code_bytes = 64u; break;
        case LILA_LHF_SKETCH_1BIT_1024:  code_bytes = 128u; break;
        case LILA_LHF_SKETCH_2BIT_1024:  code_bytes = 256u; break;
        default: return NULL;
    }

    LilaLhfIndex *idx = (LilaLhfIndex *)calloc(1, sizeof(LilaLhfIndex));
    if (!idx) return NULL;

    idx->kind = kind;
    idx->vocab_size = vocab_size;
    idx->hidden_size = hidden_size;
    idx->sketch_bytes_per_row = code_bytes + sizeof(uint16_t);
    idx->total_sketch_bytes = (size_t)vocab_size * idx->sketch_bytes_per_row;
    idx->exact_q6k_bytes = (size_t)vocab_size * (hidden_size / QK_K) * Q6_K_BLOCK_SIZE;

    idx->sketch_data = (uint8_t *)lhf_aligned_alloc(64u, (size_t)vocab_size * code_bytes);
    idx->row_scales = (uint16_t *)lhf_aligned_alloc(64u, (size_t)vocab_size * sizeof(uint16_t));
    if (!idx->sketch_data || !idx->row_scales) {
        lila_lhf_free(idx);
        return NULL;
    }

    const size_t q6k_row_bytes = (hidden_size / QK_K) * Q6_K_BLOCK_SIZE;

    #pragma omp parallel for schedule(static) if(vocab_size >= 256)
    for (uint32_t r = 0; r < vocab_size; ++r) {
        float w[1024];
        dequant_q6k_row(w, q6k_weights + (size_t)r * q6k_row_bytes, (int)hidden_size);

        if (kind == LILA_LHF_SKETCH_SUBBLOCK64) {
            float means[64];
            float amax = 0.0f;
            for (int sb = 0; sb < 64; ++sb) {
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) s += w[sb * 16 + j];
                means[sb] = s * (1.0f / 16.0f);
                float av = fabsf(means[sb]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            idx->row_scales[r] = fp32_to_fp16(d);
            int8_t *dst = (int8_t *)(idx->sketch_data + (size_t)r * 64u);
            for (int sb = 0; sb < 64; ++sb) {
                int q = (int)lrintf(means[sb] * id);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                dst[sb] = (int8_t)q;
            }
        } else if (kind == LILA_LHF_SKETCH_GROUP128) {
            float means[128];
            float amax = 0.0f;
            for (int g = 0; g < 128; ++g) {
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) s += w[g * 8 + j];
                means[g] = s * (1.0f / 8.0f);
                float av = fabsf(means[g]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            idx->row_scales[r] = fp32_to_fp16(d);
            int8_t *dst = (int8_t *)(idx->sketch_data + (size_t)r * 128u);
            for (int g = 0; g < 128; ++g) {
                int q = (int)lrintf(means[g] * id);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                dst[g] = (int8_t)q;
            }
        } else if (kind == LILA_LHF_SKETCH_1BIT_512) {
            float w512[512];
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 512; ++i) {
                w512[i] = 0.5f * (w[2 * i] + w[2 * i + 1]);
                float on_w = output_norm ? 0.5f * (output_norm[2 * i] + output_norm[2 * i + 1]) : 1.0f;
                float wt = on_w * on_w;
                num += wt * fabsf(w512[i]);
                den += wt;
            }
            float alpha = (den > 0.0f) ? (num / den) : 0.0f;
            idx->row_scales[r] = fp32_to_fp16(alpha);
            uint8_t *dst = idx->sketch_data + (size_t)r * 64u;
            for (int b = 0; b < 64; ++b) {
                uint8_t byte = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    if (w512[b * 8 + bit] >= 0.0f) byte |= (uint8_t)(1u << bit);
                }
                dst[b] = byte;
            }
        } else if (kind == LILA_LHF_SKETCH_1BIT_1024) {
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 1024; ++i) {
                float on_w = output_norm ? output_norm[i] : 1.0f;
                float wt = on_w * on_w;
                num += wt * fabsf(w[i]);
                den += wt;
            }
            float alpha = (den > 0.0f) ? (num / den) : 0.0f;
            idx->row_scales[r] = fp32_to_fp16(alpha);
            uint8_t *dst = idx->sketch_data + (size_t)r * 128u;
            for (int b = 0; b < 128; ++b) {
                uint8_t byte = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    if (w[b * 8 + bit] >= 0.0f) byte |= (uint8_t)(1u << bit);
                }
                dst[b] = byte;
            }
        } else if (kind == LILA_LHF_SKETCH_2BIT_1024) {
            /* Compute standard deviation for 2-bit levels {-1.5, -0.5, +0.5, +1.5} */
            float ss = 0.0f;
            for (int i = 0; i < 1024; ++i) ss += w[i] * w[i];
            float std_w = sqrtf(ss * (1.0f / 1024.0f));
            float step = 0.67f * std_w + 1e-12f;
            float inv_step = 1.0f / step;
            uint8_t *dst = idx->sketch_data + (size_t)r * 256u;
            float num = 0.0f, den = 0.0f;
            for (int b = 0; b < 256; ++b) {
                uint8_t packed = 0;
                for (int k = 0; k < 4; ++k) {
                    int idx_w = b * 4 + k;
                    float val = w[idx_w];
                    int q = (int)floorf(val * inv_step);
                    if (q < -2) q = -2;
                    else if (q > 1) q = 1;
                    uint8_t code = (uint8_t)(q + 2); /* 0, 1, 2, 3 -> {-1.5, -0.5, +0.5, +1.5} */
                    packed |= (uint8_t)(code << (2 * k));
                    float q_level = (float)code - 1.5f;
                    float on_w = output_norm ? output_norm[idx_w] : 1.0f;
                    float wt = on_w * on_w;
                    num += wt * val * q_level;
                    den += wt * q_level * q_level;
                }
                dst[b] = packed;
            }
            float alpha = (den > 0.0f) ? (num / den) : 0.0f;
            idx->row_scales[r] = fp32_to_fp16(alpha);
        }
    }

    return idx;
}

void lila_lhf_free(LilaLhfIndex *index) {
    if (!index) return;
    lhf_aligned_free(index->sketch_data);
    lhf_aligned_free(index->row_scales);
    free(index);
}

int lila_lhf_get_info(const LilaLhfIndex *index, LilaLhfInfo *out_info) {
    if (!index || !out_info) return -1;
    out_info->kind = index->kind;
    out_info->vocab_size = index->vocab_size;
    out_info->hidden_size = index->hidden_size;
    out_info->sketch_bytes_per_row = index->sketch_bytes_per_row;
    out_info->total_sketch_bytes = index->total_sketch_bytes;
    out_info->exact_q6k_bytes = index->exact_q6k_bytes;
    return 0;
}

/*
 * Fast Stage-1 Coarse Scoring Kernels (AVX2 + scalar fallback).
 *
 * For 1-bit sign sketches (LILA_LHF_SKETCH_1BIT_1024 and 1BIT_512):
 *   Notice that for s_j in {-1, +1} and b_j = (s_j + 1)/2 in {0, 1}:
 *     sum_j s_j * x_j = 2 * sum_{j: b_j=1} x_j - sum_j x_j.
 *   We quantize x_j into int8, precompute a 16-entry LUT per 4-bit nibble of x
 *   (where LUT[mask] = sum_{bit k in mask} qx[k], biased into uint8 [0..255]),
 *   and use _mm256_shuffle_epi8 (vpshufb) + _mm256_sad_epu8 (vpsadbw) to score
 *   256 bits (32 bytes of 1-bit codes) in 4 instructions!
 */
int lila_lhf_score_coarse(const LilaLhfIndex *index,
                          const float *x_norm,
                          float *out_coarse_scores) {
    if (!index || !x_norm || !out_coarse_scores) return -1;
    const uint32_t V = index->vocab_size;

    if (index->kind == LILA_LHF_SKETCH_SUBBLOCK64) {
        float x_sb[64];
        float amax = 0.0f;
        for (int sb = 0; sb < 64; ++sb) {
            float s = 0.0f;
            for (int j = 0; j < 16; ++j) s += x_norm[sb * 16 + j];
            x_sb[sb] = s;
            float av = fabsf(s);
            if (av > amax) amax = av;
        }
        float dx = amax / 127.0f;
        float idx_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        _Alignas(32) int8_t qx[64];
        for (int sb = 0; sb < 64; ++sb) {
            int q = (int)lrintf(x_sb[sb] * idx_s);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            qx[sb] = (int8_t)q;
        }
        #pragma omp parallel for schedule(static) if(V >= 1024)
        for (uint32_t r = 0; r < V; ++r) {
            const int8_t *w = (const int8_t *)(index->sketch_data + (size_t)r * 64u);
            int32_t acc = 0;
            for (int sb = 0; sb < 64; ++sb) acc += (int32_t)w[sb] * (int32_t)qx[sb];
            out_coarse_scores[r] = fp16_to_fp32(index->row_scales[r]) * dx * (float)acc;
        }
        return 0;
    }

    if (index->kind == LILA_LHF_SKETCH_GROUP128) {
        float x_g[128];
        float amax = 0.0f;
        for (int g = 0; g < 128; ++g) {
            float s = 0.0f;
            for (int j = 0; j < 8; ++j) s += x_norm[g * 8 + j];
            x_g[g] = s;
            float av = fabsf(s);
            if (av > amax) amax = av;
        }
        float dx = amax / 127.0f;
        float idx_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        _Alignas(32) int8_t qx[128];
        for (int g = 0; g < 128; ++g) {
            int q = (int)lrintf(x_g[g] * idx_s);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            qx[g] = (int8_t)q;
        }
        #pragma omp parallel for schedule(static) if(V >= 1024)
        for (uint32_t r = 0; r < V; ++r) {
            const int8_t *w = (const int8_t *)(index->sketch_data + (size_t)r * 128u);
            int32_t acc = 0;
            for (int g = 0; g < 128; ++g) acc += (int32_t)w[g] * (int32_t)qx[g];
            out_coarse_scores[r] = fp16_to_fp32(index->row_scales[r]) * dx * (float)acc;
        }
        return 0;
    }

    if (index->kind == LILA_LHF_SKETCH_1BIT_512 || index->kind == LILA_LHF_SKETCH_1BIT_1024) {
        const int n_dims = (index->kind == LILA_LHF_SKETCH_1BIT_512) ? 512 : 1024;
        const int n_bytes = n_dims / 8;
        float x_in[1024];
        if (n_dims == 512) {
            for (int i = 0; i < 512; ++i) x_in[i] = x_norm[2 * i] + x_norm[2 * i + 1];
        } else {
            memcpy(x_in, x_norm, 1024 * sizeof(float));
        }

        /* Precompute 4-bit nibble lookup tables (each 4-bit sum quantized to uint8 [0..255]). */
        float group4_max = 0.0f;
        for (int g = 0; g < n_dims / 4; ++g) {
            float s = fabsf(x_in[4 * g + 0]) + fabsf(x_in[4 * g + 1]) +
                      fabsf(x_in[4 * g + 2]) + fabsf(x_in[4 * g + 3]);
            if (s > group4_max) group4_max = s;
        }
        /* Signed dot product for 4 bits in {-1, +1} is in [-group4_max, +group4_max].
         * Bias by +128 into uint8 [1..255]: u = 128 + round(127 * dot / group4_max). */
        float scale = (group4_max > 0.0f) ? (group4_max / 127.0f) : 0.0f;
        float inv_scale = (group4_max > 0.0f) ? (127.0f / group4_max) : 0.0f;

        /* For AVX2 vpshufb, we process 32 bytes (256 bits) at a time.
         * However, vpshufb uses thesame 16-byte LUT across a 128-bit lane!
         * Wait: each byte has a DIFFERENT 4-bit group of x_in!
         * If we want per-dimension x_in weights without transposing, how do we do 1-bit x int8 in AVX2?
         * Or we unpack 1-bit to int8 via vpshufb + vpand + vpcmpeqb, OR we precompute a byte-wise
         * int8 x 1-bit dot product!
         * Wait: let's check both! In AVX2, expanding 32 bits (4 bytes) to 32 int8 bytes takes:
         *   vpshufb(broadcast_u32, byte_select) -> vpand(bit_mask) -> vpcmpeqb -> _mm256_sign_epi8(qx, sign)!
         * That takes only 4 AVX2 instructions per 32 elements (and uses exact per-element int8 qx)!
         */
        float amax = 0.0f;
        for (int i = 0; i < n_dims; ++i) {
            float av = fabsf(x_in[i]);
            if (av > amax) amax = av;
        }
        float dx = amax / 127.0f;
        float idx_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        _Alignas(32) int8_t qx[1024];
        for (int i = 0; i < n_dims; ++i) {
            int q = (int)lrintf(x_in[i] * idx_s);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            qx[i] = (int8_t)q;
        }
        (void)scale; (void)inv_scale;

#if defined(__AVX2__)
        const __m256i shuf_bcast = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
        );
        const __m256i bit_mask = _mm256_set1_epi64x(0x8040201008040201ULL);
        const __m256i ones_u8 = _mm256_set1_epi8(1);
        const __m256i ones_i16 = _mm256_set1_epi16(1);
#endif

        #pragma omp parallel for schedule(static) if(V >= 1024)
        for (uint32_t r = 0; r < V; ++r) {
            const uint8_t *w_bits = index->sketch_data + (size_t)r * (size_t)n_bytes;
            int32_t row_dot = 0;
#if defined(__AVX2__)
            __m256i acc32 = _mm256_setzero_si256();
            for (int b = 0; b < n_bytes; b += 4) {
                uint32_t bits32;
                memcpy(&bits32, w_bits + b, sizeof(uint32_t));
                __m256i vb = _mm256_set1_epi32((int32_t)bits32);
                __m256i bytes = _mm256_shuffle_epi8(vb, shuf_bcast);
                /* Isolate each bit: if bit is 1 -> 0xFF (-1 in two's complement), else 0x00.
                 * Or with _mm256_sign_epi8(qx, mask): if mask < 0 -> -qx, if mask > 0 -> +qx!
                 * Wait: if we compare (bytes & bit_mask) == bit_mask -> 0xFF when bit=1, 0x00 when bit=0.
                 * Then (cmp | 1) is 0xFF (-1) when bit=1, and 0x01 (+1) when bit=0!
                 * Even simpler: compare (bytes & bit_mask) == 0 -> 0xFF (-1) when bit=0, 0x00 when bit=1.
                 * Then (cmp | 1) is -1 when bit=0 and +1 when bit=1!
                 * And _mm256_sign_epi8(qx, cmp | 1) multiplies each of the 32 int8 qx values by {-1, +1} in ONE cycle!
                 */
                __m256i isolated = _mm256_and_si256(bytes, bit_mask);
                __m256i is_zero = _mm256_cmpeq_epi8(isolated, _mm256_setzero_si256());
                __m256i sign_vec = _mm256_or_si256(is_zero, ones_u8); /* -1 if bit=0, +1 if bit=1 */
                __m256i vx = _mm256_load_si256((const __m256i *)(qx + b * 8));
                __m256i signed_x = _mm256_sign_epi8(vx, sign_vec);
                __m256i sum16 = _mm256_maddubs_epi16(ones_u8, signed_x);
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(sum16, ones_i16));
            }
            row_dot = lila_hsum_i32_avx2(acc32);
#else
            for (int b = 0; b < n_bytes; ++b) {
                uint8_t byte = w_bits[b];
                for (int bit = 0; bit < 8; ++bit) {
                    int s = (byte & (1u << bit)) ? 1 : -1;
                    row_dot += s * (int32_t)qx[b * 8 + bit];
                }
            }
#endif
            out_coarse_scores[r] = fp16_to_fp32(index->row_scales[r]) * dx * (float)row_dot;
        }
        return 0;
    }

    if (index->kind == LILA_LHF_SKETCH_2BIT_1024) {
        /* 2-bit levels {-1.5, -0.5, +0.5, +1.5} = 0.5 * {-3, -1, +1, +3}.
         * Code c in {0, 1, 2, 3} -> 2*c - 3 in {-3, -1, +1, +3}.
         * Notice that (2*c) is in {0, 2, 4, 6} (unsigned!), so:
         *   sum_j (2*c_j - 3) * qx_j = 2 * sum_j c_j * qx_j - 3 * sum_j qx_j!
         * Since c_j in {0, 1, 2, 3} is unsigned and qx_j is signed int8,
         * we unpack 32 2-bit codes (from 8 bytes) in AVX2 and use _mm256_maddubs_epi16(c_vec, qx_vec)!
         */
        float amax = 0.0f;
        int32_t sum_qx = 0;
        for (int i = 0; i < 1024; ++i) {
            float av = fabsf(x_norm[i]);
            if (av > amax) amax = av;
        }
        float dx = amax / 127.0f;
        float idx_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        _Alignas(32) int8_t qx[1024];
        for (int i = 0; i < 1024; ++i) {
            int q = (int)lrintf(x_norm[i] * idx_s);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            qx[i] = (int8_t)q;
            sum_qx += q;
        }

#if defined(__AVX2__)
        const __m256i mask_03 = _mm256_set1_epi8(0x03);
        const __m256i ones_i16 = _mm256_set1_epi16(1);
        /* Reorder qx into 4 bit-plane streams per 128-element chunk (32 bytes of packed 2-bit codes)
         * so that _mm256_loadu_si256 loads 32 bytes of packed codes and 4 shifts extract 4 x 32 elements! */
        _Alignas(32) int8_t qx_planes[1024];
        for (int blk = 0; blk < 8; ++blk) {
            /* Each blk is 32 packed bytes = 128 elements */
            for (int l = 0; l < 32; ++l) {
                qx_planes[blk * 128 + 0 * 32 + l] = qx[blk * 128 + l * 4 + 0];
                qx_planes[blk * 128 + 1 * 32 + l] = qx[blk * 128 + l * 4 + 1];
                qx_planes[blk * 128 + 2 * 32 + l] = qx[blk * 128 + l * 4 + 2];
                qx_planes[blk * 128 + 3 * 32 + l] = qx[blk * 128 + l * 4 + 3];
            }
        }
#endif

        #pragma omp parallel for schedule(static) if(V >= 1024)
        for (uint32_t r = 0; r < V; ++r) {
            const uint8_t *w_2b = index->sketch_data + (size_t)r * 256u;
            int32_t sum_cq = 0;
#if defined(__AVX2__)
            __m256i acc32 = _mm256_setzero_si256();
            for (int blk = 0; blk < 8; ++blk) {
                __m256i packed = _mm256_load_si256((const __m256i *)(w_2b + blk * 32));
                __m256i c0 = _mm256_and_si256(packed, mask_03);
                __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(packed, 2), mask_03);
                __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_03);
                __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(packed, 6), mask_03);

                __m256i x0 = _mm256_load_si256((const __m256i *)(qx_planes + blk * 128 + 0 * 32));
                __m256i x1 = _mm256_load_si256((const __m256i *)(qx_planes + blk * 128 + 1 * 32));
                __m256i x2 = _mm256_load_si256((const __m256i *)(qx_planes + blk * 128 + 2 * 32));
                __m256i x3 = _mm256_load_si256((const __m256i *)(qx_planes + blk * 128 + 3 * 32));

                __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, x0), _mm256_maddubs_epi16(c1, x1));
                __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, x2), _mm256_maddubs_epi16(c3, x3));
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones_i16));
            }
            sum_cq = lila_hsum_i32_avx2(acc32);
#else
            for (int b = 0; b < 256; ++b) {
                uint8_t p = w_2b[b];
                sum_cq += (int32_t)((p >> 0) & 3u) * (int32_t)qx[b * 4 + 0]
                        + (int32_t)((p >> 2) & 3u) * (int32_t)qx[b * 4 + 1]
                        + (int32_t)((p >> 4) & 3u) * (int32_t)qx[b * 4 + 2]
                        + (int32_t)((p >> 6) & 3u) * (int32_t)qx[b * 4 + 3];
            }
#endif
            float dot_2bit = 0.5f * (float)(2 * sum_cq - 3 * sum_qx);
            out_coarse_scores[r] = fp16_to_fp32(index->row_scales[r]) * dx * dot_2bit;
        }
        return 0;
    }

    return -1;
}

typedef struct {
    float score;
    int32_t id;
} LhfHeapNode;

static inline void min_heap_sift_down(LhfHeapNode *heap, uint32_t k, uint32_t idx) {
    for (;;) {
        uint32_t left = 2u * idx + 1u;
        uint32_t right = left + 1u;
        uint32_t smallest = idx;
        if (left < k && (heap[left].score < heap[smallest].score ||
                         (heap[left].score == heap[smallest].score && heap[left].id > heap[smallest].id))) {
            smallest = left;
        }
        if (right < k && (heap[right].score < heap[smallest].score ||
                          (heap[right].score == heap[smallest].score && heap[right].id > heap[smallest].id))) {
            smallest = right;
        }
        if (smallest == idx) break;
        LhfHeapNode tmp = heap[idx];
        heap[idx] = heap[smallest];
        heap[smallest] = tmp;
        idx = smallest;
    }
}

static int cmp_int32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia > ib) - (ia < ib);
}

int lila_lhf_select_topk(const float *coarse_scores,
                         uint32_t vocab_size,
                         uint32_t top_k,
                         int32_t *out_candidate_ids) {
    if (!coarse_scores || !out_candidate_ids || vocab_size == 0 || top_k == 0) return -1;
    if (top_k >= vocab_size) {
        for (uint32_t i = 0; i < vocab_size; ++i) out_candidate_ids[i] = (int32_t)i;
        return 0;
    }

    LhfHeapNode *heap = (LhfHeapNode *)malloc((size_t)top_k * sizeof(LhfHeapNode));
    if (!heap) return -1;

    for (uint32_t i = 0; i < top_k; ++i) {
        heap[i].score = coarse_scores[i];
        heap[i].id = (int32_t)i;
    }
    for (int32_t i = (int32_t)(top_k / 2u) - 1; i >= 0; --i) {
        min_heap_sift_down(heap, top_k, (uint32_t)i);
    }

    float min_score = heap[0].score;
    for (uint32_t i = top_k; i < vocab_size; ++i) {
        float s = coarse_scores[i];
        if (s > min_score) {
            heap[0].score = s;
            heap[0].id = (int32_t)i;
            min_heap_sift_down(heap, top_k, 0u);
            min_score = heap[0].score;
        }
    }

    for (uint32_t i = 0; i < top_k; ++i) {
        out_candidate_ids[i] = heap[i].id;
    }
    free(heap);

    /* Sort candidate IDs in ascending order for sequential DRAM prefetch in Stage 2! */
    qsort(out_candidate_ids, (size_t)top_k, sizeof(int32_t), cmp_int32_asc);
    return 0;
}

int32_t lila_lhf_forward_q6k(const LilaLhfIndex *index,
                             const uint8_t *q6k_weights,
                             const float *x_norm,
                             uint32_t top_k,
                             float *coarse_scratch,
                             int32_t *cand_scratch,
                             float *out_logits) {
    if (!index || !q6k_weights || !x_norm || top_k == 0) return -1;
    const uint32_t V = index->vocab_size;
    const uint32_t H = index->hidden_size;
    if (top_k > V) top_k = V;

    int own_coarse = 0, own_cand = 0;
    if (!coarse_scratch) {
        coarse_scratch = (float *)malloc((size_t)V * sizeof(float));
        own_coarse = 1;
    }
    if (!cand_scratch) {
        cand_scratch = (int32_t *)malloc((size_t)top_k * sizeof(int32_t));
        own_cand = 1;
    }
    if (!coarse_scratch || !cand_scratch) {
        if (own_coarse) free(coarse_scratch);
        if (own_cand) free(cand_scratch);
        return -1;
    }

    if (lila_lhf_score_coarse(index, x_norm, coarse_scratch) != 0 ||
        lila_lhf_select_topk(coarse_scratch, V, top_k, cand_scratch) != 0) {
        if (own_coarse) free(coarse_scratch);
        if (own_cand) free(cand_scratch);
        return -1;
    }

    if (out_logits) {
        for (uint32_t i = 0; i < V; ++i) out_logits[i] = -1e30f;
    }

    const int bpr = (int)(H / QK_K);
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    LilaQ8KBlock qx[4];
    quantize_vec_q8k(qx, x_norm, (int)H);

    float best_logit = -FLT_MAX;
    int32_t best_id = cand_scratch[0];

    #pragma omp parallel for schedule(static) if(top_k >= 256)
    for (uint32_t k = 0; k < top_k; ++k) {
        int32_t id = cand_scratch[k];
        if (k + 2u < top_k) {
            const uint8_t *pf = q6k_weights + (size_t)cand_scratch[k + 2u] * row_bytes;
            LILA_PREFETCH(pf);
            LILA_PREFETCH(pf + 256);
        }
        float val = q6k_dot_q8k_simd(q6k_weights + (size_t)id * row_bytes, qx, bpr);
        if (out_logits) out_logits[id] = val;
        coarse_scratch[k] = val; /* reuse first top_k entries for thread-safe argmax */
    }

    for (uint32_t k = 0; k < top_k; ++k) {
        float val = coarse_scratch[k];
        int32_t id = cand_scratch[k];
        if (val > best_logit || (val == best_logit && id < best_id)) {
            best_logit = val;
            best_id = id;
        }
    }

    if (own_coarse) free(coarse_scratch);
    if (own_cand) free(cand_scratch);
    return best_id;
}

static double compute_kl_div(const float *exact_logits,
                             const int32_t *selected_ids,
                             uint32_t top_k,
                             uint32_t vocab_size,
                             float temperature) {
    float inv_t = 1.0f / temperature;
    float max_e = exact_logits[0];
    for (uint32_t i = 1; i < vocab_size; ++i) {
        if (exact_logits[i] > max_e) max_e = exact_logits[i];
    }
    double sum_e = 0.0;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        sum_e += exp((double)(exact_logits[i] - max_e) * (double)inv_t);
    }

    /* Check probability mass captured by the top_k selected candidates.
     * In a filtered softmax where non-selected logits are -inf (or masked out),
     * P_filtered(i) = P_exact(i) / Z_keep for i in S.
     * To avoid infinite KL when a tiny tail token is dropped, we use the standard
     * epsilon-floored / unnormalized mass loss KL(P_exact || P_filtered_eps) = -log(Z_keep)
     * when P_filtered renormalizes over S + epsilon tail, or exact total variation /
     * log-mass loss: KL = -log(sum_{i in S} P_exact(i)). */
    double sum_keep = 0.0;
    for (uint32_t k = 0; k < top_k; ++k) {
        int32_t id = selected_ids[k];
        if (id >= 0 && (uint32_t)id < vocab_size) {
            sum_keep += exp((double)(exact_logits[id] - max_e) * (double)inv_t);
        }
    }
    double mass_ratio = (sum_e > 0.0) ? (sum_keep / sum_e) : 1.0;
    if (mass_ratio <= 1e-15) return 34.538776;
    if (mass_ratio >= 1.0) return 0.0;
    return -log(mass_ratio);
}

int lila_lhf_evaluate_metrics(const LilaLhfIndex *index,
                              const float *exact_logits,
                              const float *coarse_scores,
                              uint32_t top_k,
                              LilaLhfEvalMetrics *out_metrics) {
    if (!index || !exact_logits || !coarse_scores || !out_metrics || top_k == 0) return -1;
    const uint32_t V = index->vocab_size;
    if (top_k > V) top_k = V;

    memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->top_k = top_k;

    /* 1. Find exact top-1 and exact top-64 */
    int32_t exact_top1 = 0;
    float exact_best = exact_logits[0];
    for (uint32_t i = 1; i < V; ++i) {
        if (exact_logits[i] > exact_best) {
            exact_best = exact_logits[i];
            exact_top1 = (int32_t)i;
        }
    }
    out_metrics->exact_top1_id = exact_top1;
    out_metrics->exact_top1_logit = exact_best;

    /* Compute 0-indexed rank of exact_top1 in coarse_scores */
    float target_coarse = coarse_scores[exact_top1];
    uint32_t rank = 0;
    for (uint32_t i = 0; i < V; ++i) {
        if ((int32_t)i == exact_top1) continue;
        if (coarse_scores[i] > target_coarse ||
            (coarse_scores[i] == target_coarse && (int32_t)i < exact_top1)) {
            rank++;
        }
    }
    out_metrics->true_top1_coarse_rank = rank;

    /* 2. Select top-K coarse candidates */
    int32_t *cands = (int32_t *)malloc((size_t)top_k * sizeof(int32_t));
    if (!cands) return -1;
    if (lila_lhf_select_topk(coarse_scores, V, top_k, cands) != 0) {
        free(cands);
        return -1;
    }

    int32_t filt_top1 = cands[0];
    float filt_best = exact_logits[filt_top1];
    for (uint32_t k = 1; k < top_k; ++k) {
        int32_t id = cands[k];
        float val = exact_logits[id];
        if (val > filt_best || (val == filt_best && id < filt_top1)) {
            filt_best = val;
            filt_top1 = id;
        }
    }
    out_metrics->filtered_top1_id = filt_top1;
    out_metrics->filtered_top1_logit = filt_best;
    out_metrics->top1_match = (filt_top1 == exact_top1) ? 1 : 0;

    /* 3. Exact top-10 and top-64 recall */
    uint32_t n_top = (V < 64u) ? V : 64u;
    int32_t exact_top64[64];
    if (lila_lhf_select_topk(exact_logits, V, n_top, exact_top64) == 0) {
        /* Sort exact_top64 descending by exact_logits */
        for (uint32_t i = 0; i < n_top; ++i) {
            for (uint32_t j = i + 1; j < n_top; ++j) {
                if (exact_logits[exact_top64[j]] > exact_logits[exact_top64[i]]) {
                    int32_t t = exact_top64[i];
                    exact_top64[i] = exact_top64[j];
                    exact_top64[j] = t;
                }
            }
        }
        uint32_t r10 = 0, r64 = 0;
        for (uint32_t i = 0; i < n_top; ++i) {
            int32_t tid = exact_top64[i];
            if (bsearch(&tid, cands, (size_t)top_k, sizeof(int32_t), cmp_int32_asc) != NULL) {
                r64++;
                if (i < 10u) r10++;
            }
        }
        out_metrics->top10_recall_count = r10;
        out_metrics->top64_recall_count = r64;
    }

    /* 4. KL divergence at T=1.0 and T=0.7 */
    out_metrics->kl_divergence = compute_kl_div(exact_logits, cands, top_k, V, 1.0f);
    out_metrics->kl_divergence_t07 = compute_kl_div(exact_logits, cands, top_k, V, 0.7f);

    /* 5. Exact DRAM byte accounting */
    size_t row_q6k_bytes = (index->hidden_size / QK_K) * Q6_K_BLOCK_SIZE;
    out_metrics->coarse_bytes_read = index->total_sketch_bytes;
    out_metrics->fine_bytes_read = (size_t)top_k * row_q6k_bytes;
    out_metrics->total_bytes_read = out_metrics->coarse_bytes_read + out_metrics->fine_bytes_read;
    out_metrics->bandwidth_reduction_ratio =
        (out_metrics->total_bytes_read > 0)
            ? ((double)index->exact_q6k_bytes / (double)out_metrics->total_bytes_read)
            : 1.0;

    free(cands);
    return 0;
}
