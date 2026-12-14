/*
 * Q4_K Dequantization — Native GGUF format support
 * 
 * Instead of re-quantizing GGUF weights to FigQuant (lossy),
 * we store Q4_K blocks directly in the .asi and dequantize here.
 * Same quality as llama.cpp — no double quantization.
 *
 * Q4_K block layout (144 bytes → 256 float values):
 *   uint16_t d;        // FP16 super-block scale
 *   uint16_t dmin;     // FP16 super-block min
 *   uint8_t scales[12]; // Sub-block scales/mins (packed)
 *   uint8_t qs[128];   // 4-bit quantized values
 */

#ifndef LILA_Q4K_H
#define LILA_Q4K_H

#include <stdint.h>
#include "asi_cpu.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__) || defined(__AVX512F__) || defined(__SSE2__)
#define LILA_PREFETCH(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
#define LILA_PREFETCH(p) __builtin_prefetch((p), 0, 3)
#else
#define LILA_PREFETCH(p) ((void)0)
#endif

#define QK_K 256
#define Q4_K_BLOCK_SIZE 144

/* FP16 -> FP32 conversion */
static inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    
    if (exp == 0) {
        if (mant == 0) {
            uint32_t result = sign;
            float f;
            memcpy(&f, &result, 4);
            return f;
        }
        /* Denormalized */
        while (!(mant & 0x400)) { mant <<= 1; exp--; }
        exp++; mant &= ~0x400;
    } else if (exp == 31) {
        uint32_t result = sign | 0x7F800000 | (mant << 13);
        float f;
        memcpy(&f, &result, 4);
        return f;
    }
    
    uint32_t result = sign | ((exp + 112) << 23) | (mant << 13);
    float f;
    memcpy(&f, &result, 4);
    return f;
#endif
}

/* FP32 -> FP16 conversion */
static inline uint16_t fp32_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
#endif
}

/*
 * Dequantize a Q4_K block (256 values).
 * Matches llama.cpp's dequantize_row_q4_K exactly.
 *
 * Layout: 4 iterations of 64 weights each.
 * Per iteration: 32 bytes of qs encode 64 nibbles (low=sub-block A, high=sub-block B).
 * Each pair of sub-blocks uses TWO scale/min values decoded via get_scale_min_k4.
 */

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static inline void dequant_q4k_block(float *out, const uint8_t *block) {
    uint16_t d_raw, dmin_raw;
    memcpy(&d_raw, block, 2);
    memcpy(&dmin_raw, block + 2, 2);
    
    float d = fp16_to_fp32(d_raw);
    float min = fp16_to_fp32(dmin_raw);
    
    const uint8_t *scales_packed = block + 4;   /* 12 bytes */
    const uint8_t *qs = block + 16;             /* 128 bytes */
    
    int is = 0;
    float *y = out;
    
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        
        get_scale_min_k4(is + 0, scales_packed, &sc, &m);
        float d1 = d * sc;
        float m1 = min * m;
        
        get_scale_min_k4(is + 1, scales_packed, &sc, &m);
        float d2 = d * sc;
        float m2 = min * m;
        
        /* Low nibbles → 32 elements with scale d1, min m1 */
        for (int l = 0; l < 32; ++l) {
            *y++ = d1 * (qs[l] & 0xF) - m1;
        }
        /* High nibbles → 32 elements with scale d2, min m2 */
        for (int l = 0; l < 32; ++l) {
            *y++ = d2 * (qs[l] >> 4) - m2;
        }
        
        qs += 32;
        is += 2;
    }
}

/*
 * Fast Q4_K x Q8_K matrix-vector multiply.
 *
 * Quantizes the input vector `vec` once into 256-element Q8 blocks (8 sub-blocks of 32),
 * then uses AVX2 integer SIMD (_mm256_maddubs_epi16 + _mm256_madd_epi16) to compute
 * 32 multiply-adds per instruction directly on packed 4-bit nibbles.
 */
typedef struct {
    _Alignas(32) int8_t qs[QK_K];
    int16_t bsums[16];
    float d;
    uint8_t _pad[28];
} LilaQ8KBlock;

static inline LilaQ8KBlock *lila_q8k_alloc(size_t n) {
    if (n == 0) return NULL;
#if defined(_WIN32)
    return (LilaQ8KBlock *)_aligned_malloc(n * sizeof(LilaQ8KBlock), 32);
#else
    return (LilaQ8KBlock *)aligned_alloc(32, n * sizeof(LilaQ8KBlock));
#endif
}

static inline void quantize_vec_q8k_strided(LilaQ8KBlock *dst, int dst_stride, const float *vec, int cols) {
    int blocks = (cols + QK_K - 1) / QK_K;
    for (int b = 0; b < blocks; b++) {
        LilaQ8KBlock *out_b = dst + (size_t)b * dst_stride;
        int base = b * QK_K;
        int avail_blk = cols - base;
        if (avail_blk > QK_K) avail_blk = QK_K;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if (avail_blk == QK_K) {
            const float *vp = vec + base;
            __m512 vmax = _mm512_setzero_ps();
            for (int sb = 0; sb < 4; sb++) {
                const float *sp = vp + sb * 64;
                __m512 m0 = _mm512_abs_ps(_mm512_loadu_ps(sp + 0));
                __m512 m1 = _mm512_abs_ps(_mm512_loadu_ps(sp + 16));
                __m512 m2 = _mm512_abs_ps(_mm512_loadu_ps(sp + 32));
                __m512 m3 = _mm512_abs_ps(_mm512_loadu_ps(sp + 48));
                vmax = _mm512_max_ps(vmax, _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3)));
            }
            float amax = _mm512_reduce_max_ps(vmax);
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_b->d = d;

            __m512 vid = _mm512_set1_ps(id);
            const __m128i ones8 = _mm_set1_epi8(1);
            const __m128i ones16_128 = _mm_set1_epi16(1);
            for (int sb = 0; sb < 4; sb++) {
                const float *sp = vp + sb * 64;
                for (int q = 0; q < 4; q++) {
                    __m512i i32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(sp + q * 16), vid));
                    __m128i q16 = _mm512_cvtsepi32_epi8(i32);
                    _mm_storeu_si128((__m128i *)(out_b->qs + sb * 64 + q * 16), q16);
                    __m128i h = _mm_madd_epi16(_mm_maddubs_epi16(ones8, q16), ones16_128);
                    h = _mm_hadd_epi32(h, h);
                    h = _mm_hadd_epi32(h, h);
                    out_b->bsums[sb * 4 + q] = (int16_t)_mm_cvtsi128_si32(h);
                }
            }
            continue;
        }
#elif defined(__AVX2__)
        if (avail_blk == QK_K) {
            const float *vp = vec + base;
            __m256 sign_mask = _mm256_set1_ps(-0.0f);
            __m256 vmax = _mm256_setzero_ps();
            for (int sb = 0; sb < 8; sb++) {
                const float *sp = vp + sb * 32;
                __m256 m0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 0));
                __m256 m1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 8));
                __m256 m2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 16));
                __m256 m3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 24));
                __m256 m01 = _mm256_max_ps(m0, m1);
                __m256 m23 = _mm256_max_ps(m2, m3);
                vmax = _mm256_max_ps(vmax, _mm256_max_ps(m01, m23));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float amax = _mm_cvtss_f32(m128);
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_b->d = d;

            __m256 vid = _mm256_set1_ps(id);
            const __m128i ones8 = _mm_set1_epi8(1);
            const __m128i ones16_128 = _mm_set1_epi16(1);
            for (int sb = 0; sb < 8; sb++) {
                const float *sp = vp + sb * 32;
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 0), vid));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 8), vid));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 16), vid));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 24), vid));

                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_storeu_si256((__m256i *)(out_b->qs + sb * 32), q8);

                __m128i qlo = _mm256_castsi256_si128(q8);
                __m128i qhi = _mm256_extracti128_si256(q8, 1);
                __m128i h0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qlo), ones16_128);
                __m128i h1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qhi), ones16_128);
                __m128i ht = _mm_hadd_epi32(h0, h1);
                ht = _mm_hadd_epi32(ht, ht);
                out_b->bsums[sb * 2 + 0] = (int16_t)_mm_cvtsi128_si32(ht);
                out_b->bsums[sb * 2 + 1] = (int16_t)_mm_extract_epi32(ht, 1);
            }
            continue;
        }
#elif defined(__aarch64__)
        if (avail_blk == QK_K) {
            const float *vp = vec + base;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int l = 0; l < QK_K; l += 16) {
                float32x4_t m0 = vabsq_f32(vld1q_f32(vp + l + 0));
                float32x4_t m1 = vabsq_f32(vld1q_f32(vp + l + 4));
                float32x4_t m2 = vabsq_f32(vld1q_f32(vp + l + 8));
                float32x4_t m3 = vabsq_f32(vld1q_f32(vp + l + 12));
                vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            }
            float amax = vmaxvq_f32(vmax);
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_b->d = d;
            float32x4_t vid = vdupq_n_f32(id);
            for (int sb = 0; sb < 16; sb++) {
                const float *sp = vp + sb * 16;
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 0), vid));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 4), vid));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 8), vid));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 12), vid));
                int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                int8x16_t q8 = vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23));
                vst1q_s8(out_b->qs + sb * 16, q8);
                out_b->bsums[sb] = (int16_t)vaddvq_s16(vpaddlq_s8(q8));
            }
            continue;
        }
#endif
        float amax = 0.0f;
        for (int l = 0; l < avail_blk; l++) {
            float av = fabsf(vec[base + l]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_b->d = d;
        for (int k = 0; k < 16; k++) out_b->bsums[k] = 0;
        for (int l = 0; l < avail_blk; l++) {
            int q = (int)lrintf(vec[base + l] * id);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            out_b->qs[l] = (int8_t)q;
            out_b->bsums[l >> 4] += (int16_t)q;
        }
        for (int l = avail_blk; l < QK_K; l++) {
            out_b->qs[l] = 0;
        }
    }
}

static inline void quantize_vec_q8k(LilaQ8KBlock *dst, const float *vec, int cols) {
    quantize_vec_q8k_strided(dst, 1, vec, cols);
}

#if defined(__AVX2__) || defined(__AVX512F__)
static inline int32_t lila_hsum_i32_avx2(__m256i v) {
    __m128i vlow  = _mm256_castsi256_si128(v);
    __m128i vhigh = _mm256_extracti128_si256(v, 1);
    __m128i sum128 = _mm_add_epi32(vlow, vhigh);
    __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    __m128i sum64 = _mm_add_epi32(sum128, hi64);
    __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
    __m128i sum32 = _mm_add_epi32(sum64, hi32);
    return _mm_cvtsi128_si32(sum32);
}

static inline float lila_hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}
#endif

#if defined(__AVX2__)
static inline void lila_q4k_unpack_scales_avx2(const uint8_t *sp, uint32_t *sc03_out, uint32_t *sc47_out, __m256i *vmn16_out) {
    uint32_t utmp[3];
    memcpy(utmp, sp, 12);
    *sc03_out = utmp[0] & 0x3F3F3F3Fu;
    *sc47_out = (utmp[2] & 0x0F0F0F0Fu) | ((utmp[0] >> 2) & 0x30303030u);
    uint32_t mn03 = utmp[1] & 0x3F3F3F3Fu;
    uint32_t mn47 = ((utmp[2] >> 4) & 0x0F0F0F0Fu) | ((utmp[1] >> 2) & 0x30303030u);
    __m128i mn_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int32_t)mn47, (int32_t)mn03));
    *vmn16_out = _mm256_set_m128i(
        _mm_unpackhi_epi16(mn_16, mn_16),
        _mm_unpacklo_epi16(mn_16, mn_16));
}
#endif

static inline float q4k_dot_q8k_simd(const uint8_t *row_blocks, const LilaQ8KBlock *qx, int blocks_per_row) {
#if defined(__AVX2__)
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 sum_vec = _mm256_setzero_ps();
    float bias = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_blocks + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw, dmin_raw;
        memcpy(&d_raw, block, 2);
        memcpy(&dmin_raw, block + 2, 2);

        float d = fp16_to_fp32(d_raw);
        float min = fp16_to_fp32(dmin_raw);

        const uint8_t *scales_packed = block + 4;
        const uint8_t *qs = block + 16;
        const LilaQ8KBlock *xb = &qx[b];

        __m256i sumi = _mm256_setzero_si256();
        uint32_t sc03, sc47;
        __m256i vmn16;
        lila_q4k_unpack_scales_avx2(scales_packed, &sc03, &sc47, &vmn16);
        int32_t sum_mins = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16, _mm256_loadu_si256((const __m256i *)xb->bsums)));

        for (int sb = 0; sb < 8; sb += 2) {
            uint32_t sw = (sb < 4) ? sc03 : sc47;
            uint16_t sc_lo = (uint16_t)(uint8_t)(sw >> ((sb & 2) ? 16 : 0));
            uint16_t sc_hi = (uint16_t)(uint8_t)(sw >> ((sb & 2) ? 24 : 8));

            __m256i qbits = _mm256_loadu_si256((const __m256i *)qs);
            __m256i q_lo = _mm256_and_si256(qbits, mask_0f);
            __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_0f);

            __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
            __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xb->qs + (sb + 1) * 32));

#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
            __m256i d_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, x_lo);
            __m256i d_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, x_hi);
            __m256i p_lo = _mm256_mullo_epi32(d_lo, _mm256_set1_epi32((int32_t)sc_lo));
            __m256i p_hi = _mm256_mullo_epi32(d_hi, _mm256_set1_epi32((int32_t)sc_hi));
#else
            __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), _mm256_set1_epi16((int16_t)sc_lo));
            __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), _mm256_set1_epi16((int16_t)sc_hi));
#endif
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p_lo, p_hi));

            qs += 32;
        }
        float xd = xb->d;
        sum_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d * xd), sum_vec);
        bias += (min * xd) * (float)sum_mins;
    }
    return lila_hsum_f32_avx2(sum_vec) - bias;
#elif defined(__aarch64__)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    float total_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_blocks + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw, dmin_raw;
        memcpy(&d_raw, block, 2);
        memcpy(&dmin_raw, block + 2, 2);
        float d = fp16_to_fp32(d_raw);
        float min = fp16_to_fp32(dmin_raw);

        const uint8_t *scales_packed = block + 4;
        const uint8_t *qs = block + 16;
        const LilaQ8KBlock *xb = &qx[b];

        int32_t sumi = 0;
        int32_t sum_mins = 0;
        int is = 0;
        for (int sb = 0; sb < 8; sb += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales_packed, &sc1, &m1);
            get_scale_min_k4(is + 1, scales_packed, &sc2, &m2);

            int32x4_t acc_lo = vdupq_n_s32(0);
            int32x4_t acc_hi = vdupq_n_s32(0);
            for (int c = 0; c < 2; c++) {
                uint8x16_t qbits = vld1q_u8(qs + c * 16);
                int8x16_t q_lo = vreinterpretq_s8_u8(vandq_u8(qbits, mask_0f));
                int8x16_t q_hi = vreinterpretq_s8_u8(vshrq_n_u8(qbits, 4));
                int8x16_t x_lo = vld1q_s8(xb->qs + sb * 32 + c * 16);
                int8x16_t x_hi = vld1q_s8(xb->qs + (sb + 1) * 32 + c * 16);
#if defined(__ARM_FEATURE_DOTPROD)
                acc_lo = vdotq_s32(acc_lo, q_lo, x_lo);
                acc_hi = vdotq_s32(acc_hi, q_hi, x_hi);
#else
                int16x8_t p_lo0 = vmull_s8(vget_low_s8(q_lo), vget_low_s8(x_lo));
                int16x8_t p_lo1 = vmull_s8(vget_high_s8(q_lo), vget_high_s8(x_lo));
                acc_lo = vpadalq_s16(acc_lo, p_lo0);
                acc_lo = vpadalq_s16(acc_lo, p_lo1);
                int16x8_t p_hi0 = vmull_s8(vget_low_s8(q_hi), vget_low_s8(x_hi));
                int16x8_t p_hi1 = vmull_s8(vget_high_s8(q_hi), vget_high_s8(x_hi));
                acc_hi = vpadalq_s16(acc_hi, p_hi0);
                acc_hi = vpadalq_s16(acc_hi, p_hi1);
#endif
            }
            sumi += vaddvq_s32(acc_lo) * (int32_t)sc1 + vaddvq_s32(acc_hi) * (int32_t)sc2;
            sum_mins += (int32_t)m1 * ((int32_t)xb->bsums[sb * 2 + 0] + (int32_t)xb->bsums[sb * 2 + 1])
                      + (int32_t)m2 * ((int32_t)xb->bsums[(sb + 1) * 2 + 0] + (int32_t)xb->bsums[(sb + 1) * 2 + 1]);
            qs += 32;
            is += 2;
        }
        float xd = xb->d;
        total_sum += (d * xd) * (float)sumi - (min * xd) * (float)sum_mins;
    }
    return total_sum;
#else
    float total_sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_blocks + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw, dmin_raw;
        memcpy(&d_raw, block, 2);
        memcpy(&dmin_raw, block + 2, 2);
        float d = fp16_to_fp32(d_raw);
        float min = fp16_to_fp32(dmin_raw);
        const uint8_t *scales_packed = block + 4;
        const uint8_t *qs = block + 16;
        const LilaQ8KBlock *xb = &qx[b];
        int32_t sumi = 0, sum_mins = 0;
        int is = 0;
        for (int sb = 0; sb < 8; sb += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales_packed, &sc1, &m1);
            get_scale_min_k4(is + 1, scales_packed, &sc2, &m2);
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += (int32_t)(qs[l] & 0x0F) * (int32_t)xb->qs[sb * 32 + l];
                s2 += (int32_t)(qs[l] >> 4) * (int32_t)xb->qs[(sb + 1) * 32 + l];
            }
            sumi += s1 * (int32_t)sc1 + s2 * (int32_t)sc2;
            sum_mins += (int32_t)m1 * ((int32_t)xb->bsums[sb * 2 + 0] + (int32_t)xb->bsums[sb * 2 + 1])
                      + (int32_t)m2 * ((int32_t)xb->bsums[(sb + 1) * 2 + 0] + (int32_t)xb->bsums[(sb + 1) * 2 + 1]);
            qs += 32;
            is += 2;
        }
        float xd = xb->d;
        total_sum += (d * xd) * (float)sumi - (min * xd) * (float)sum_mins;
    }
    return total_sum;
#endif
}

static inline float q4k_dot_q8k_avx2(const uint8_t *row_blocks, const LilaQ8KBlock *qx, int blocks_per_row) {
    return q4k_dot_q8k_simd(row_blocks, qx, blocks_per_row);
}

#if defined(__AVX2__)

static inline void q4k_dot2_q8k_avx2(const uint8_t *r0, const uint8_t *r1,
                                     const LilaQ8KBlock *qx, int blocks_per_row,
                                     float *out0, float *out1) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i zero128 = _mm_setzero_si128();
    const __m256i shuf_s0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1);
    const __m256i shuf_s1 = _mm256_setr_epi8(2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_s2 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5);
    const __m256i shuf_s3 = _mm256_setr_epi8(6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_s4 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9);
    const __m256i shuf_s5 = _mm256_setr_epi8(10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_s6 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13);
    const __m256i shuf_s7 = _mm256_setr_epi8(14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
    __m256 sum_vec0 = _mm256_setzero_ps();
    __m256 sum_vec1 = _mm256_setzero_ps();
    float bias0 = 0.0f, bias1 = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *b0 = r0 + (size_t)b * Q4_K_BLOCK_SIZE;
        const uint8_t *b1 = r1 + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d0_r, m0_r, d1_r, m1_r;
        memcpy(&d0_r, b0, 2); memcpy(&m0_r, b0 + 2, 2);
        memcpy(&d1_r, b1, 2); memcpy(&m1_r, b1 + 2, 2);
        float d0 = fp16_to_fp32(d0_r), min0 = fp16_to_fp32(m0_r);
        float d1 = fp16_to_fp32(d1_r), min1 = fp16_to_fp32(m1_r);
        const uint8_t *sp0 = b0 + 4, *qs0 = b0 + 16;
        const uint8_t *sp1 = b1 + 4, *qs1 = b1 + 16;
        const LilaQ8KBlock *xb = &qx[b];

        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();
        uint32_t sc0_03, sc0_47, sc1_03, sc1_47;
        __m256i vmn16_0, vmn16_1;
        lila_q4k_unpack_scales_avx2(sp0, &sc0_03, &sc0_47, &vmn16_0);
        lila_q4k_unpack_scales_avx2(sp1, &sc1_03, &sc1_47, &vmn16_1);
        __m256i vb = _mm256_loadu_si256((const __m256i *)xb->bsums);
        int32_t mins0 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16_0, vb));
        int32_t mins1 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16_1, vb));

        __m128i sc8_0 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int32_t)sc0_47, (int32_t)sc0_03), zero128);
        __m128i sc8_1 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int32_t)sc1_47, (int32_t)sc1_03), zero128);
        __m256i sc_b0 = _mm256_broadcastsi128_si256(sc8_0);
        __m256i sc_b1 = _mm256_broadcastsi128_si256(sc8_1);

        #define LILA_Q4_DOT2_SB(SB, SH_A, SH_B) do { \
            __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xb->qs + (SB) * 32)); \
            __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xb->qs + ((SB) + 1) * 32)); \
            __m256i qb0 = _mm256_loadu_si256((const __m256i *)qs0); \
            __m256i qb1 = _mm256_loadu_si256((const __m256i *)qs1); \
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, mask_0f), x_lo), _mm256_shuffle_epi8(sc_b0, (SH_A)))); \
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), mask_0f), x_hi), _mm256_shuffle_epi8(sc_b0, (SH_B)))); \
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, mask_0f), x_lo), _mm256_shuffle_epi8(sc_b1, (SH_A)))); \
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), mask_0f), x_hi), _mm256_shuffle_epi8(sc_b1, (SH_B)))); \
            qs0 += 32; qs1 += 32; \
        } while (0)
        LILA_Q4_DOT2_SB(0, shuf_s0, shuf_s1);
        LILA_Q4_DOT2_SB(2, shuf_s2, shuf_s3);
        LILA_Q4_DOT2_SB(4, shuf_s4, shuf_s5);
        LILA_Q4_DOT2_SB(6, shuf_s6, shuf_s7);
        #undef LILA_Q4_DOT2_SB

        float xd = xb->d;
        sum_vec0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), _mm256_set1_ps(d0 * xd), sum_vec0);
        sum_vec1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), _mm256_set1_ps(d1 * xd), sum_vec1);
        bias0 += (min0 * xd) * (float)mins0;
        bias1 += (min1 * xd) * (float)mins1;
    }
    *out0 = lila_hsum_f32_avx2(sum_vec0) - bias0;
    *out1 = lila_hsum_f32_avx2(sum_vec1) - bias1;
}
#endif

static inline void q4k_matvec(float *out, const uint8_t *weight_data, const float *vec,
                              int rows, int cols) {
    int blocks_per_row = (cols + QK_K - 1) / QK_K;

#if defined(__AVX2__)
    LilaQ8KBlock stack_qx[64];
    LilaQ8KBlock *qx = (blocks_per_row <= 64)
        ? stack_qx
        : lila_q8k_alloc((size_t)blocks_per_row);
    if (qx) {
        quantize_vec_q8k(qx, vec, cols);
        const size_t row_bytes = (size_t)blocks_per_row * Q4_K_BLOCK_SIZE;
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int i = 0; i < rows; i++) {
            const uint8_t *rp = weight_data + (size_t)i * row_bytes;
            if (i + 2 < rows) {
                _mm_prefetch((const char *)(rp + 2 * row_bytes), _MM_HINT_T0);
            }
            out[i] = q4k_dot_q8k_avx2(rp, qx, blocks_per_row);
        }
        if (qx != stack_qx) free(qx);
        return;
    }
#endif

    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        const uint8_t *row_blocks = weight_data + (size_t)i * blocks_per_row * Q4_K_BLOCK_SIZE;
        float block_vals[QK_K];
        for (int b = 0; b < blocks_per_row; b++) {
            dequant_q4k_block(block_vals, row_blocks + (size_t)b * Q4_K_BLOCK_SIZE);
            int col_start = b * QK_K;
            int col_end = col_start + QK_K;
            if (col_end > cols) col_end = cols;
            for (int j = col_start; j < col_end; j++) {
                sum += block_vals[j - col_start] * vec[j];
            }
        }
        out[i] = sum;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════ */
/*  Q6_K Dequantization (for embedding lookup)                               */
/*  Block: 210 bytes → 256 float values                                      */
/*  Layout: ql[128] + qh[64] + scales[16] + d(fp16)                         */
/* ═══════════════════════════════════════════════════════════════════════════ */

#define Q6_K_BLOCK_SIZE 210

static inline void dequant_q6k_block(float *out, const uint8_t *block) {
    const uint8_t *ql = block;           /* 128 bytes: low 4 bits */
    const uint8_t *qh = block + 128;     /* 64 bytes: high 2 bits */
    const int8_t *sc = (const int8_t *)(block + 192); /* 16 bytes: int8 scales */
    uint16_t d_raw;
    memcpy(&d_raw, block + 208, 2);      /* fp16 super-block scale */
    float d = fp16_to_fp32(d_raw);

    float *y = out;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l >> 4;
            int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y  += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/*
 * Dequantize a single embedding row from Q6_K format.
 * Each row = hidden_size/256 blocks × 210 bytes/block.
 */
static inline void dequant_q6k_row(float *out, const uint8_t *row_data, int hidden_size) {
    int n_blocks = (hidden_size + 255) / 256;
    for (int b = 0; b < n_blocks; b++) {
        if (b * 256 + 256 <= hidden_size) {
            dequant_q6k_block(out + b * 256, row_data + (size_t)b * Q6_K_BLOCK_SIZE);
        } else {
            float tmp[256];
            dequant_q6k_block(tmp, row_data + (size_t)b * Q6_K_BLOCK_SIZE);
            memcpy(out + b * 256, tmp, (size_t)(hidden_size - b * 256) * sizeof(float));
        }
    }
}

static inline float q6k_dot_q8k_simd(const uint8_t *row_ptr, const LilaQ8KBlock *qx, int blocks_per_row) {
#if defined(__AVX2__)
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    __m256 sum_vec = _mm256_setzero_ps();
    float bias = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        const uint8_t *ql = block;
        const uint8_t *qh = block + 128;
        const int8_t *scales = (const int8_t *)(block + 192);
        uint16_t d_raw;
        memcpy(&d_raw, block + 208, 2);
        float d = fp16_to_fp32(d_raw);
        const LilaQ8KBlock *xb = &qx[b];

        __m256i sumi = _mm256_setzero_si256();
        int32_t sum_bias = 0;

        for (int half = 0; half < 2; half++) {
            const uint8_t *ql_h = ql + half * 64;
            const uint8_t *qh_h = qh + half * 32;
            const int8_t  *sc_h = scales + half * 8;
            int sb_base = half * 4;

            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql_h + 0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql_h + 32));
            __m256i qh0 = _mm256_loadu_si256((const __m256i *)qh_h);

            __m256i u_vecs[4];
            u_vecs[0] = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(qh0, mask_03), 4));
            u_vecs[1] = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_03), 4));
            u_vecs[2] = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask_03), 4));
            u_vecs[3] = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask_03), 4));

            __m128i sc8 = _mm_loadl_epi64((const __m128i *)sc_h);
            __m128i sc16 = _mm_cvtepi8_epi16(sc8);
            __m128i bsums128 = _mm_loadu_si128((const __m128i *)(xb->bsums + sb_base * 2));
            __m128i bprod32 = _mm_madd_epi16(sc16, bsums128);
            __m128i bsum_hi = _mm_unpackhi_epi64(bprod32, bprod32);
            __m128i bsum64 = _mm_add_epi32(bprod32, bsum_hi);
            __m128i bsum32 = _mm_add_epi32(bsum64, _mm_shuffle_epi32(bsum64, _MM_SHUFFLE(1, 1, 1, 1)));
            sum_bias += _mm_cvtsi128_si32(bsum32);

            for (int q = 0; q < 4; q++) {
                int sb = sb_base + q;
                __m256i x_vec = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
                __m256i dp32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u_vecs[q], x_vec);
                __m256i sc_vec32 = _mm256_set_m128i(_mm_set1_epi32((int32_t)sc_h[q * 2 + 1]),
                                                    _mm_set1_epi32((int32_t)sc_h[q * 2 + 0]));
                sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(dp32, sc_vec32));
#else
                __m256i prod16 = _mm256_maddubs_epi16(u_vecs[q], x_vec);
                __m128i vs0 = _mm_set1_epi16((int16_t)sc_h[q * 2 + 0]);
                __m128i vs1 = _mm_set1_epi16((int16_t)sc_h[q * 2 + 1]);
                __m256i sc_vec16 = _mm256_set_m128i(vs1, vs0);
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(prod16, sc_vec16));
#endif
            }
        }
        float xd = d * xb->d;
        sum_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(xd), sum_vec);
        bias += 32.0f * xd * (float)sum_bias;
    }
    return lila_hsum_f32_avx2(sum_vec) - bias;
#elif defined(__aarch64__)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint8x16_t mask_03 = vdupq_n_u8(0x03);
    float total_sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        const uint8_t *ql = block;
        const uint8_t *qh = block + 128;
        const int8_t *scales = (const int8_t *)(block + 192);
        uint16_t d_raw;
        memcpy(&d_raw, block + 208, 2);
        float d = fp16_to_fp32(d_raw);
        const LilaQ8KBlock *xb = &qx[b];

        int32_t sumi = 0;
        int32_t sum_bias = 0;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql_h = ql + half * 64;
            const uint8_t *qh_h = qh + half * 32;
            const int8_t  *sc_h = scales + half * 8;
            int sb_base = half * 4;
            for (int c = 0; c < 2; c++) {
                uint8x16_t ql0 = vld1q_u8(ql_h + c * 16);
                uint8x16_t ql1 = vld1q_u8(ql_h + 32 + c * 16);
                uint8x16_t qh0 = vld1q_u8(qh_h + c * 16);

                int8x16_t u0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8(vandq_u8(qh0, mask_03), 4)));
                int8x16_t u1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), mask_03), 4)));
                int8x16_t u2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), mask_03), 4)));
                int8x16_t u3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4)));

                int8x16_t us[4] = {u0, u1, u2, u3};
                for (int q = 0; q < 4; q++) {
                    int sb = sb_base + q;
                    int8x16_t xv = vld1q_s8(xb->qs + sb * 32 + c * 16);
                    int32x4_t acc = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
                    acc = vdotq_s32(acc, us[q], xv);
#else
                    int16x8_t p0 = vmull_s8(vget_low_s8(us[q]), vget_low_s8(xv));
                    int16x8_t p1 = vmull_s8(vget_high_s8(us[q]), vget_high_s8(xv));
                    acc = vpadalq_s16(acc, p0);
                    acc = vpadalq_s16(acc, p1);
#endif
                    int sc_val = (int)sc_h[q * 2 + c];
                    sumi += vaddvq_s32(acc) * sc_val;
                    sum_bias += sc_val * (int32_t)xb->bsums[sb * 2 + c];
                }
            }
        }
        float xd = d * xb->d;
        total_sum += xd * (float)(sumi - 32 * sum_bias);
    }
    return total_sum;
#else
    float total_sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        const uint8_t *ql = block;
        const uint8_t *qh = block + 128;
        const int8_t *scales = (const int8_t *)(block + 192);
        uint16_t d_raw;
        memcpy(&d_raw, block + 208, 2);
        float d = fp16_to_fp32(d_raw);
        const LilaQ8KBlock *xb = &qx[b];
        int32_t sumi = 0, sum_bias = 0;
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql_h = ql + half * 64;
            const uint8_t *qh_h = qh + half * 32;
            const int8_t  *sc_h = scales + half * 8;
            int sb_base = half * 4;
            for (int l = 0; l < 32; l++) {
                int is = l >> 4;
                int8_t u0 = (int8_t)((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4));
                int8_t u1 = (int8_t)((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4));
                int8_t u2 = (int8_t)((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4));
                int8_t u3 = (int8_t)((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4));
                sumi += (int32_t)sc_h[is + 0] * u0 * xb->qs[(sb_base + 0) * 32 + l]
                      + (int32_t)sc_h[is + 2] * u1 * xb->qs[(sb_base + 1) * 32 + l]
                      + (int32_t)sc_h[is + 4] * u2 * xb->qs[(sb_base + 2) * 32 + l]
                      + (int32_t)sc_h[is + 6] * u3 * xb->qs[(sb_base + 3) * 32 + l];
            }
            for (int q = 0; q < 8; q++) {
                sum_bias += (int32_t)sc_h[q] * (int32_t)xb->bsums[sb_base * 2 + q];
            }
        }
        float xd = d * xb->d;
        total_sum += xd * (float)(sumi - 32 * sum_bias);
    }
    return total_sum;
#endif
}

static inline float q6k_dot_q8k_avx2(const uint8_t *row_ptr, const LilaQ8KBlock *qx, int blocks_per_row) {
    return q6k_dot_q8k_simd(row_ptr, qx, blocks_per_row);
}

#if defined(__AVX2__)

static inline int32_t lila_q6k_hsum_bsums_sse(__m128i sc8, __m128i bs128) {
    __m128i bp = _mm_madd_epi16(sc8, bs128);
    __m128i bp_hi = _mm_unpackhi_epi64(bp, bp);
    __m128i bp_64 = _mm_add_epi32(bp, bp_hi);
    return _mm_cvtsi128_si32(_mm_add_epi32(bp_64, _mm_shuffle_epi32(bp_64, _MM_SHUFFLE(1, 1, 1, 1))));
}

static inline void q6k_dot2_q8k_avx2(const uint8_t *r0, const uint8_t *r1,
                                     const LilaQ8KBlock *qx, int blocks_per_row,
                                     float *out0, float *out1) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i shuf_q0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_q1 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_q2 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_q3 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
    __m256 sum_vec0 = _mm256_setzero_ps();
    __m256 sum_vec1 = _mm256_setzero_ps();
    float bias0 = 0.0f, bias1 = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *b0 = r0 + (size_t)b * Q6_K_BLOCK_SIZE;
        const uint8_t *b1 = r1 + (size_t)b * Q6_K_BLOCK_SIZE;
        uint16_t d0_r, d1_r;
        memcpy(&d0_r, b0 + 208, 2);
        memcpy(&d1_r, b1 + 208, 2);
        float d0 = fp16_to_fp32(d0_r), d1 = fp16_to_fp32(d1_r);
        const LilaQ8KBlock *xb = &qx[b];

        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();
        int32_t sbias0 = 0, sbias1 = 0;

        for (int half = 0; half < 2; half++) {
            const uint8_t *ql0_h = b0 + half * 64, *qh0_h = b0 + 128 + half * 32;
            const int8_t  *sc0_h = (const int8_t *)(b0 + 192) + half * 8;
            const uint8_t *ql1_h = b1 + half * 64, *qh1_h = b1 + 128 + half * 32;
            const int8_t  *sc1_h = (const int8_t *)(b1 + 192) + half * 8;
            int sb_base = half * 4;

            __m128i sc8_0 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc0_h));
            __m128i sc8_1 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc1_h));
            __m256i sc_b0 = _mm256_broadcastsi128_si256(sc8_0);
            __m256i sc_b1 = _mm256_broadcastsi128_si256(sc8_1);
            __m128i bs128 = _mm_loadu_si128((const __m128i *)(xb->bsums + sb_base * 2));
            sbias0 += lila_q6k_hsum_bsums_sse(sc8_0, bs128);
            sbias1 += lila_q6k_hsum_bsums_sse(sc8_1, bs128);

            __m256i ql00 = _mm256_loadu_si256((const __m256i *)(ql0_h + 0));
            __m256i ql01 = _mm256_loadu_si256((const __m256i *)(ql0_h + 32));
            __m256i qh00 = _mm256_loadu_si256((const __m256i *)qh0_h);

            __m256i u0 = _mm256_or_si256(_mm256_and_si256(ql00, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh00, mask_03), 4));
            __m256i xv0 = _mm256_loadu_si256((const __m256i *)(xb->qs + (sb_base + 0) * 32));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv0), _mm256_shuffle_epi8(sc_b0, shuf_q0)));

            u0 = _mm256_or_si256(_mm256_and_si256(ql01, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 2), mask_03), 4));
            __m256i xv1 = _mm256_loadu_si256((const __m256i *)(xb->qs + (sb_base + 1) * 32));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv1), _mm256_shuffle_epi8(sc_b0, shuf_q1)));

            u0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql00, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 4), mask_03), 4));
            __m256i xv2 = _mm256_loadu_si256((const __m256i *)(xb->qs + (sb_base + 2) * 32));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv2), _mm256_shuffle_epi8(sc_b0, shuf_q2)));

            u0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql01, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 6), mask_03), 4));
            __m256i xv3 = _mm256_loadu_si256((const __m256i *)(xb->qs + (sb_base + 3) * 32));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv3), _mm256_shuffle_epi8(sc_b0, shuf_q3)));

            __m256i ql10 = _mm256_loadu_si256((const __m256i *)(ql1_h + 0));
            __m256i ql11 = _mm256_loadu_si256((const __m256i *)(ql1_h + 32));
            __m256i qh10 = _mm256_loadu_si256((const __m256i *)qh1_h);

            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql10, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh10, mask_03), 4));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv0), _mm256_shuffle_epi8(sc_b1, shuf_q0)));

            u1 = _mm256_or_si256(_mm256_and_si256(ql11, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 2), mask_03), 4));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv1), _mm256_shuffle_epi8(sc_b1, shuf_q1)));

            u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql10, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 4), mask_03), 4));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv2), _mm256_shuffle_epi8(sc_b1, shuf_q2)));

            u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql11, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 6), mask_03), 4));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv3), _mm256_shuffle_epi8(sc_b1, shuf_q3)));
        }
        float xd0 = d0 * xb->d, xd1 = d1 * xb->d;
        sum_vec0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), _mm256_set1_ps(xd0), sum_vec0);
        sum_vec1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), _mm256_set1_ps(xd1), sum_vec1);
        bias0 += 32.0f * xd0 * (float)sbias0;
        bias1 += 32.0f * xd1 * (float)sbias1;
    }
    *out0 = lila_hsum_f32_avx2(sum_vec0) - bias0;
    *out1 = lila_hsum_f32_avx2(sum_vec1) - bias1;
}
#endif

/*
 * Fast Q6_K x Q8_K matrix-vector multiply (for LM head & Q6_K projections).
 * Uses (q6_signed) = u6 - 32 so u6 is unsigned [0..63].
 */
static inline void q6k_matvec(float *out, const uint8_t *weight_data, const float *vec,
                              int rows, int cols) {
    int blocks_per_row = (cols + QK_K - 1) / QK_K;

#if defined(__AVX2__)
    LilaQ8KBlock stack_qx[64];
    LilaQ8KBlock *qx = (blocks_per_row <= 64)
        ? stack_qx
        : lila_q8k_alloc((size_t)blocks_per_row);
    if (qx) {
        quantize_vec_q8k(qx, vec, cols);
        const size_t row_bytes = (size_t)blocks_per_row * Q6_K_BLOCK_SIZE;
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int i = 0; i < rows; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            if (i + 2 < rows) {
                _mm_prefetch((const char *)(row_ptr + 2 * row_bytes), _MM_HINT_T0);
                _mm_prefetch((const char *)(row_ptr + 2 * row_bytes + 64), _MM_HINT_T0);
            }
            out[i] = q6k_dot_q8k_avx2(row_ptr, qx, blocks_per_row);
        }
        if (qx != stack_qx) free(qx);
        return;
    }
#endif

    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int i = 0; i < rows; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * blocks_per_row * Q6_K_BLOCK_SIZE;
        float sum = 0.0f;
        float tmp[QK_K];
        for (int b = 0; b < blocks_per_row; b++) {
            dequant_q6k_block(tmp, row_ptr + (size_t)b * Q6_K_BLOCK_SIZE);
            int col_start = b * QK_K;
            int col_end = col_start + QK_K;
            if (col_end > cols) col_end = cols;
            for (int j = col_start; j < col_end; j++) {
                sum += tmp[j - col_start] * vec[j];
            }
        }
        out[i] = sum;
    }
}

#if defined(__AVX2__)
static inline void lila_q4k_unpack_row_avx2(const uint8_t *row_ptr, int bpr,
                                            uint8_t *u_out, __m256i *vsc_out,
                                            __m256i *vmn16_out, float *d_out, float *m_out) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < bpr; b++) {
        const uint8_t *b0 = row_ptr + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t dr0, mr0;
        memcpy(&dr0, b0, 2);
        memcpy(&mr0, b0 + 2, 2);
        d_out[b] = fp16_to_fp32(dr0);
        m_out[b] = fp16_to_fp32(mr0);
        uint32_t sc03, sc47;
        lila_q4k_unpack_scales_avx2(b0 + 4, &sc03, &sc47, &vmn16_out[b]);
        const uint8_t *qs0 = b0 + 16;
        for (int sb = 0; sb < 8; sb += 2) {
            uint32_t sw = (sb < 4) ? sc03 : sc47;
            int sh = (sb & 2) ? 16 : 0;
            vsc_out[b * 8 + sb + 0] = _mm256_set1_epi16((int16_t)(uint8_t)(sw >> sh));
            vsc_out[b * 8 + sb + 1] = _mm256_set1_epi16((int16_t)(uint8_t)(sw >> (sh + 8)));
            __m256i q0 = _mm256_loadu_si256((const __m256i *)(qs0 + (sb >> 1) * 32));
            _mm256_store_si256((__m256i *)(u_out + b * 256 + sb * 32), _mm256_and_si256(q0, mask_0f));
            _mm256_store_si256((__m256i *)(u_out + b * 256 + (sb + 1) * 32), _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_0f));
        }
    }
}
#endif

/*
 * Batched Q4_K x Q8_K matrix-matrix multiply for fast prefill.
 * vecs: [n_tokens, cols], out: [n_tokens, rows]
 * Unpacks each Q4_K block ONCE and accumulates 4 tokens in YMM registers.
 */
#if defined(__AVX2__)
#if defined(__GNUC__) || defined(__clang__)
#define LILA_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define LILA_ALWAYS_INLINE static inline
#endif

LILA_ALWAYS_INLINE void lila_q4k_2xK_reg_avx2(
    const uint8_t *row_ptr0, const uint8_t *row_ptr1,
    const LilaQ8KBlock *qx_all, int n_tokens, int t0, int k_cnt,
    int blocks_per_row, float *out, int total_rows, int row_idx) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i zero128 = _mm_setzero_si128();
    const __m256i shuf_s0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1);
    const __m256i shuf_s1 = _mm256_setr_epi8(2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_s2 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5);
    const __m256i shuf_s3 = _mm256_setr_epi8(6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_s4 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9);
    const __m256i shuf_s5 = _mm256_setr_epi8(10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_s6 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13);
    const __m256i shuf_s7 = _mm256_setr_epi8(14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);

    _Alignas(32) float sv[2][4][8] = {{{0}}};
    float bias[2][4] = {{0}};

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block0 = row_ptr0 + (size_t)b * Q4_K_BLOCK_SIZE;
        const uint8_t *block1 = row_ptr1 + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw0, dmin_raw0, d_raw1, dmin_raw1;
        memcpy(&d_raw0, block0, 2);
        memcpy(&dmin_raw0, block0 + 2, 2);
        memcpy(&d_raw1, block1, 2);
        memcpy(&dmin_raw1, block1 + 2, 2);
        float d0 = fp16_to_fp32(d_raw0), min0 = fp16_to_fp32(dmin_raw0);
        float d1 = fp16_to_fp32(d_raw1), min1 = fp16_to_fp32(dmin_raw1);
        const uint8_t *sp0 = block0 + 4, *qs0 = block0 + 16;
        const uint8_t *sp1 = block1 + 4, *qs1 = block1 + 16;

        const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t0;
        uint32_t sc03_0, sc47_0, sc03_1, sc47_1;
        __m256i vmn16_0, vmn16_1;
        lila_q4k_unpack_scales_avx2(sp0, &sc03_0, &sc47_0, &vmn16_0);
        lila_q4k_unpack_scales_avx2(sp1, &sc03_1, &sc47_1, &vmn16_1);

        __m256i sumi0[4], sumi1[4];
        int32_t mins0[4], mins1[4];
        for (int k = 0; k < k_cnt; k++) {
            __m256i vb = _mm256_loadu_si256((const __m256i *)xb[k].bsums);
            mins0[k] = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16_0, vb));
            mins1[k] = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16_1, vb));
            sumi0[k] = _mm256_setzero_si256();
            sumi1[k] = _mm256_setzero_si256();
        }

        __m128i sc8_0 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int32_t)sc47_0, (int32_t)sc03_0), zero128);
        __m128i sc8_1 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int32_t)sc47_1, (int32_t)sc03_1), zero128);
        __m256i sc_b0 = _mm256_broadcastsi128_si256(sc8_0);
        __m256i sc_b1 = _mm256_broadcastsi128_si256(sc8_1);

        #define LILA_Q4_2XK_SB(SB, SH_A, SH_B) do { \
            __m256i qb0 = _mm256_loadu_si256((const __m256i *)qs0); \
            __m256i qb1 = _mm256_loadu_si256((const __m256i *)qs1); \
            __m256i q_lo0 = _mm256_and_si256(qb0, mask_0f); \
            __m256i q_lo1 = _mm256_and_si256(qb1, mask_0f); \
            __m256i q_hi0 = _mm256_and_si256(_mm256_srli_epi16(qb0, 4), mask_0f); \
            __m256i q_hi1 = _mm256_and_si256(_mm256_srli_epi16(qb1, 4), mask_0f); \
            __m256i vsc0_lo = _mm256_shuffle_epi8(sc_b0, (SH_A)); \
            __m256i vsc1_lo = _mm256_shuffle_epi8(sc_b1, (SH_A)); \
            __m256i vsc0_hi = _mm256_shuffle_epi8(sc_b0, (SH_B)); \
            __m256i vsc1_hi = _mm256_shuffle_epi8(sc_b1, (SH_B)); \
            for (int k = 0; k < k_cnt; k++) { \
                __m256i xl = _mm256_loadu_si256((const __m256i *)(xb[k].qs + (SB) * 32)); \
                __m256i xh = _mm256_loadu_si256((const __m256i *)(xb[k].qs + ((SB) + 1) * 32)); \
                sumi0[k] = _mm256_add_epi32(sumi0[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo0, xl), vsc0_lo)); \
                sumi1[k] = _mm256_add_epi32(sumi1[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo1, xl), vsc1_lo)); \
                sumi0[k] = _mm256_add_epi32(sumi0[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi0, xh), vsc0_hi)); \
                sumi1[k] = _mm256_add_epi32(sumi1[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi1, xh), vsc1_hi)); \
            } \
            qs0 += 32; qs1 += 32; \
        } while (0)
        LILA_Q4_2XK_SB(0, shuf_s0, shuf_s1);
        LILA_Q4_2XK_SB(2, shuf_s2, shuf_s3);
        LILA_Q4_2XK_SB(4, shuf_s4, shuf_s5);
        LILA_Q4_2XK_SB(6, shuf_s6, shuf_s7);
        #undef LILA_Q4_2XK_SB

        for (int k = 0; k < k_cnt; k++) {
            float xd = xb[k].d;
            __m256 s0 = _mm256_load_ps(sv[0][k]);
            __m256 s1 = _mm256_load_ps(sv[1][k]);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0[k]), _mm256_set1_ps(d0 * xd), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1[k]), _mm256_set1_ps(d1 * xd), s1);
            _mm256_store_ps(sv[0][k], s0);
            _mm256_store_ps(sv[1][k], s1);
            bias[0][k] += (min0 * xd) * (float)mins0[k];
            bias[1][k] += (min1 * xd) * (float)mins1[k];
        }
    }
    for (int k = 0; k < k_cnt; k++) {
        out[(size_t)(t0 + k) * total_rows + row_idx + 0] = lila_hsum_f32_avx2(_mm256_load_ps(sv[0][k])) - bias[0][k];
        out[(size_t)(t0 + k) * total_rows + row_idx + 1] = lila_hsum_f32_avx2(_mm256_load_ps(sv[1][k])) - bias[1][k];
    }
}

LILA_ALWAYS_INLINE void lila_q4k_1xK_reg_avx2(
    const uint8_t *row_ptr, const LilaQ8KBlock *qx_all,
    int n_tokens, int t0, int k_cnt,
    int blocks_per_row, float *out, int total_rows, int row_idx) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i zero128 = _mm_setzero_si128();
    const __m256i shuf_s0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1);
    const __m256i shuf_s1 = _mm256_setr_epi8(2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_s2 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5);
    const __m256i shuf_s3 = _mm256_setr_epi8(6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_s4 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9);
    const __m256i shuf_s5 = _mm256_setr_epi8(10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_s6 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13);
    const __m256i shuf_s7 = _mm256_setr_epi8(14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);

    __m256 sum_vec[4];
    float bias[4] = {0};
    for (int k = 0; k < k_cnt; k++) sum_vec[k] = _mm256_setzero_ps();

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_ptr + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw, dmin_raw;
        memcpy(&d_raw, block, 2);
        memcpy(&dmin_raw, block + 2, 2);
        float d = fp16_to_fp32(d_raw), min = fp16_to_fp32(dmin_raw);
        const uint8_t *scales_packed = block + 4;
        const uint8_t *qs = block + 16;
        const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t0;

        uint32_t sc03, sc47;
        __m256i vmn16;
        lila_q4k_unpack_scales_avx2(scales_packed, &sc03, &sc47, &vmn16);

        __m256i sumi[4];
        int32_t mins[4];
        for (int k = 0; k < k_cnt; k++) {
            mins[k] = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn16, _mm256_loadu_si256((const __m256i *)xb[k].bsums)));
            sumi[k] = _mm256_setzero_si256();
        }

        __m128i sc8 = _mm_unpacklo_epi8(_mm_set_epi32(0, 0, (int32_t)sc47, (int32_t)sc03), zero128);
        __m256i sc_b = _mm256_broadcastsi128_si256(sc8);

        #define LILA_Q4_1XK_SB(SB, SH_A, SH_B) do { \
            __m256i qbits = _mm256_loadu_si256((const __m256i *)qs); \
            __m256i q_lo = _mm256_and_si256(qbits, mask_0f); \
            __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_0f); \
            __m256i vsc1 = _mm256_shuffle_epi8(sc_b, (SH_A)); \
            __m256i vsc2 = _mm256_shuffle_epi8(sc_b, (SH_B)); \
            for (int k = 0; k < k_cnt; k++) { \
                __m256i xl = _mm256_loadu_si256((const __m256i *)(xb[k].qs + (SB) * 32)); \
                __m256i xh = _mm256_loadu_si256((const __m256i *)(xb[k].qs + ((SB) + 1) * 32)); \
                __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, xl), vsc1); \
                __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, xh), vsc2); \
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(pl, ph)); \
            } \
            qs += 32; \
        } while (0)
        LILA_Q4_1XK_SB(0, shuf_s0, shuf_s1);
        LILA_Q4_1XK_SB(2, shuf_s2, shuf_s3);
        LILA_Q4_1XK_SB(4, shuf_s4, shuf_s5);
        LILA_Q4_1XK_SB(6, shuf_s6, shuf_s7);
        #undef LILA_Q4_1XK_SB

        for (int k = 0; k < k_cnt; k++) {
            float xd = xb[k].d;
            sum_vec[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[k]), _mm256_set1_ps(d * xd), sum_vec[k]);
            bias[k] += (min * xd) * (float)mins[k];
        }
    }
    for (int k = 0; k < k_cnt; k++) {
        out[(size_t)(t0 + k) * total_rows + row_idx] = lila_hsum_f32_avx2(sum_vec[k]) - bias[k];
    }
}
#endif

/*
 * Batched Q4_K x Q8_K matrix-matrix multiply for fast prefill.
 * vecs: [n_tokens, cols], out: [n_tokens, rows]
 * Unpacks each Q4_K block ONCE and accumulates 4 tokens in YMM registers.
 */
static inline void q4k_matmul_batch_q8k_range(float *out, const uint8_t *weight_data,
                                              const LilaQ8KBlock *qx_all,
                                              int n_tokens, int row_start, int row_end,
                                              int total_rows, int blocks_per_row) {
    const size_t row_bytes = (size_t)blocks_per_row * Q4_K_BLOCK_SIZE;
#if defined(__AVX2__)
    if (n_tokens >= 16 && blocks_per_row <= 16) {
        const int T_CHUNK = (blocks_per_row <= 4) ? 128 : ((blocks_per_row <= 8) ? 64 : 32);
        _Alignas(32) uint8_t u0[16 * 256];
        _Alignas(32) uint8_t u1[16 * 256];
        _Alignas(32) __m256i vsc0_arr[16 * 8];
        _Alignas(32) __m256i vsc1_arr[16 * 8];
        _Alignas(32) __m256i vmn0_arr[16];
        _Alignas(32) __m256i vmn1_arr[16];
        float d0_arr[16], m0_arr[16], d1_arr[16], m1_arr[16];
        _Alignas(32) float tile_out[8][128];

        for (int t_chunk = 0; t_chunk < n_tokens; t_chunk += T_CHUNK) {
            int nt = n_tokens - t_chunk;
            if (nt > T_CHUNK) nt = T_CHUNK;

            for (int i_tile = row_start; i_tile < row_end; i_tile += 8) {
                int r_cnt = row_end - i_tile;
                if (r_cnt > 8) r_cnt = 8;

                int r = 0;
                for (; r + 1 < r_cnt; r += 2) {
                    int i = i_tile + r;
                    const uint8_t *rp0 = weight_data + (size_t)i * row_bytes;
                    const uint8_t *rp1 = rp0 + row_bytes;
                    if (i + 3 < row_end) {
                        LILA_PREFETCH(rp0 + 2 * row_bytes);
                        LILA_PREFETCH(rp1 + 2 * row_bytes);
                        if (row_bytes > 256) {
                            LILA_PREFETCH(rp0 + 2 * row_bytes + 256);
                            LILA_PREFETCH(rp1 + 2 * row_bytes + 256);
                        }
                    }

                    lila_q4k_unpack_row_avx2(rp0, blocks_per_row, u0, vsc0_arr, vmn0_arr, d0_arr, m0_arr);
                    lila_q4k_unpack_row_avx2(rp1, blocks_per_row, u1, vsc1_arr, vmn1_arr, d1_arr, m1_arr);

                    int t0 = 0;
                    for (; t0 + 3 < nt; t0 += 4) {
                        __m256 sv00 = _mm256_setzero_ps(), sv01 = _mm256_setzero_ps();
                        __m256 sv02 = _mm256_setzero_ps(), sv03 = _mm256_setzero_ps();
                        __m256 sv10 = _mm256_setzero_ps(), sv11 = _mm256_setzero_ps();
                        __m256 sv12 = _mm256_setzero_ps(), sv13 = _mm256_setzero_ps();
                        float bias00 = 0.0f, bias01 = 0.0f, bias02 = 0.0f, bias03 = 0.0f;
                        float bias10 = 0.0f, bias11 = 0.0f, bias12 = 0.0f, bias13 = 0.0f;

                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb0 = qx_all + (size_t)b * n_tokens + (t_chunk + t0);
                            const LilaQ8KBlock *xb1 = xb0 + 1;
                            const LilaQ8KBlock *xb2 = xb0 + 2;
                            const LilaQ8KBlock *xb3 = xb0 + 3;

                            __m256i sum00 = _mm256_setzero_si256(), sum01 = _mm256_setzero_si256();
                            __m256i sum02 = _mm256_setzero_si256(), sum03 = _mm256_setzero_si256();
                            __m256i sum10 = _mm256_setzero_si256(), sum11 = _mm256_setzero_si256();
                            __m256i sum12 = _mm256_setzero_si256(), sum13 = _mm256_setzero_si256();

                            const uint8_t *ub0 = u0 + b * 256;
                            const uint8_t *ub1 = u1 + b * 256;
                            const __m256i *vsc0_b = vsc0_arr + b * 8;
                            const __m256i *vsc1_b = vsc1_arr + b * 8;

                            for (int sb = 0; sb < 8; sb++) {
                                int sb_off = sb * 32;
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb_off));
                                __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + sb_off));
                                __m256i vsc0 = vsc0_b[sb];
                                __m256i vsc1 = vsc1_b[sb];

                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb0->qs + sb_off));
                                sum00 = _mm256_add_epi32(sum00, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum10 = _mm256_add_epi32(sum10, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb1->qs + sb_off));
                                sum01 = _mm256_add_epi32(sum01, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum11 = _mm256_add_epi32(sum11, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb2->qs + sb_off));
                                sum02 = _mm256_add_epi32(sum02, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum12 = _mm256_add_epi32(sum12, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb3->qs + sb_off));
                                sum03 = _mm256_add_epi32(sum03, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum13 = _mm256_add_epi32(sum13, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));
                            }

                            __m256i bs0 = _mm256_loadu_si256((const __m256i *)xb0->bsums);
                            __m256i bs1 = _mm256_loadu_si256((const __m256i *)xb1->bsums);
                            __m256i bs2 = _mm256_loadu_si256((const __m256i *)xb2->bsums);
                            __m256i bs3 = _mm256_loadu_si256((const __m256i *)xb3->bsums);

                            __m256i vmn0 = vmn0_arr[b], vmn1 = vmn1_arr[b];
                            int32_t s00 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0, bs0));
                            int32_t s01 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0, bs1));
                            int32_t s02 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0, bs2));
                            int32_t s03 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0, bs3));
                            int32_t s10 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn1, bs0));
                            int32_t s11 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn1, bs1));
                            int32_t s12 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn1, bs2));
                            int32_t s13 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn1, bs3));

                            float xd0 = xb0->d, xd1 = xb1->d, xd2 = xb2->d, xd3 = xb3->d;
                            float d0 = d0_arr[b], min0 = m0_arr[b];
                            float d1 = d1_arr[b], min1 = m1_arr[b];
                            sv00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum00), _mm256_set1_ps(d0 * xd0), sv00);
                            sv01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum01), _mm256_set1_ps(d0 * xd1), sv01);
                            sv02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum02), _mm256_set1_ps(d0 * xd2), sv02);
                            sv03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum03), _mm256_set1_ps(d0 * xd3), sv03);
                            sv10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum10), _mm256_set1_ps(d1 * xd0), sv10);
                            sv11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum11), _mm256_set1_ps(d1 * xd1), sv11);
                            sv12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum12), _mm256_set1_ps(d1 * xd2), sv12);
                            sv13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum13), _mm256_set1_ps(d1 * xd3), sv13);

                            bias00 += (min0 * xd0) * (float)s00; bias01 += (min0 * xd1) * (float)s01;
                            bias02 += (min0 * xd2) * (float)s02; bias03 += (min0 * xd3) * (float)s03;
                            bias10 += (min1 * xd0) * (float)s10; bias11 += (min1 * xd1) * (float)s11;
                            bias12 += (min1 * xd2) * (float)s12; bias13 += (min1 * xd3) * (float)s13;
                        }
                        tile_out[r + 0][t0 + 0] = lila_hsum_f32_avx2(sv00) - bias00;
                        tile_out[r + 0][t0 + 1] = lila_hsum_f32_avx2(sv01) - bias01;
                        tile_out[r + 0][t0 + 2] = lila_hsum_f32_avx2(sv02) - bias02;
                        tile_out[r + 0][t0 + 3] = lila_hsum_f32_avx2(sv03) - bias03;
                        tile_out[r + 1][t0 + 0] = lila_hsum_f32_avx2(sv10) - bias10;
                        tile_out[r + 1][t0 + 1] = lila_hsum_f32_avx2(sv11) - bias11;
                        tile_out[r + 1][t0 + 2] = lila_hsum_f32_avx2(sv12) - bias12;
                        tile_out[r + 1][t0 + 3] = lila_hsum_f32_avx2(sv13) - bias13;
                    }
                    for (int t = t0; t < nt; t++) {
                        __m256 sv0 = _mm256_setzero_ps(), sv1 = _mm256_setzero_ps();
                        float bias0 = 0.0f, bias1 = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t_chunk + t);
                            __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
                            const uint8_t *ub0 = u0 + b * 256, *ub1 = u1 + b * 256;
                            const __m256i *vsc0_b = vsc0_arr + b * 8, *vsc1_b = vsc1_arr + b * 8;
                            for (int sb = 0; sb < 8; sb++) {
                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb * 32));
                                __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + sb * 32));
                                sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0_b[sb]));
                                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1_b[sb]));
                            }
                            __m256i bs = _mm256_loadu_si256((const __m256i *)xb->bsums);
                            int32_t s0 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0_arr[b], bs));
                            int32_t s1 = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn1_arr[b], bs));
                            float xd = xb->d;
                            sv0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), _mm256_set1_ps(d0_arr[b] * xd), sv0);
                            sv1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), _mm256_set1_ps(d1_arr[b] * xd), sv1);
                            bias0 += (m0_arr[b] * xd) * (float)s0;
                            bias1 += (m1_arr[b] * xd) * (float)s1;
                        }
                        tile_out[r + 0][t] = lila_hsum_f32_avx2(sv0) - bias0;
                        tile_out[r + 1][t] = lila_hsum_f32_avx2(sv1) - bias1;
                    }
                }
                if (r < r_cnt) {
                    int i = i_tile + r;
                    lila_q4k_unpack_row_avx2(weight_data + (size_t)i * row_bytes, blocks_per_row,
                                             u0, vsc0_arr, vmn0_arr, d0_arr, m0_arr);
                    for (int t = 0; t < nt; t++) {
                        __m256 sum_vec = _mm256_setzero_ps();
                        float bias = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t_chunk + t);
                            __m256i sumi = _mm256_setzero_si256();
                            const uint8_t *ub0 = u0 + b * 256;
                            const __m256i *vsc_b = vsc0_arr + b * 8;
                            for (int sb = 0; sb < 8; sb++) {
                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb * 32));
                                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc_b[sb]));
                            }
                            int32_t s = lila_hsum_i32_avx2(_mm256_madd_epi16(vmn0_arr[b], _mm256_loadu_si256((const __m256i *)xb->bsums)));
                            float xd = xb->d;
                            sum_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(d0_arr[b] * xd), sum_vec);
                            bias += (m0_arr[b] * xd) * (float)s;
                        }
                        tile_out[r][t] = lila_hsum_f32_avx2(sum_vec) - bias;
                    }
                }

                for (int t = 0; t < nt; t++) {
                    float *dst = out + (size_t)(t_chunk + t) * total_rows + i_tile;
                    for (int r2 = 0; r2 < r_cnt; r2++) {
                        dst[r2] = tile_out[r2][t];
                    }
                }
            }
        }
        return;
    }

    const int T_TILE = 32;

    for (int t_tile = 0; t_tile < n_tokens; t_tile += T_TILE) {
        int t_end = t_tile + T_TILE;
        if (t_end > n_tokens) t_end = n_tokens;

        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t *row_ptr0 = weight_data + (size_t)i * row_bytes;
            const uint8_t *row_ptr1 = row_ptr0 + row_bytes;
            if (i + 3 < row_end) {
                LILA_PREFETCH(row_ptr0 + 2 * row_bytes);
                LILA_PREFETCH(row_ptr1 + 2 * row_bytes);
            }
            int t0 = t_tile;
            for (; t0 + 3 < t_end; t0 += 4) {
                lila_q4k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 4,
                                      blocks_per_row, out, total_rows, i);
            }
            int rem = t_end - t0;
            if (rem == 3) {
                lila_q4k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 3,
                                      blocks_per_row, out, total_rows, i);
            } else if (rem == 2) {
                lila_q4k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 2,
                                      blocks_per_row, out, total_rows, i);
            } else if (rem == 1) {
                lila_q4k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 1,
                                      blocks_per_row, out, total_rows, i);
            }
        }
        for (; i < row_end; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            int t0 = t_tile;
            for (; t0 + 3 < t_end; t0 += 4) {
                lila_q4k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 4,
                                      blocks_per_row, out, total_rows, i);
            }
            int rem = t_end - t0;
            if (rem == 3) {
                lila_q4k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 3,
                                      blocks_per_row, out, total_rows, i);
            } else if (rem == 2) {
                lila_q4k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 2,
                                      blocks_per_row, out, total_rows, i);
            } else if (rem == 1) {
                lila_q4k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 1,
                                      blocks_per_row, out, total_rows, i);
            }
        }
    }
#elif defined(__aarch64__)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);

    for (int i = row_start; i < row_end; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
        if (i + 2 < row_end) {
            LILA_PREFETCH(row_ptr + 2 * row_bytes);
        }
        for (int t0 = 0; t0 < n_tokens; t0 += 32) {
            int nt = n_tokens - t0;
            if (nt > 32) nt = 32;
            float acc[32];
            for (int t = 0; t < nt; t++) acc[t] = 0.0f;

            for (int b = 0; b < blocks_per_row; b++) {
                const uint8_t *block = row_ptr + (size_t)b * Q4_K_BLOCK_SIZE;
                uint16_t d_raw, dmin_raw;
                memcpy(&d_raw, block, 2);
                memcpy(&dmin_raw, block + 2, 2);
                float d = fp16_to_fp32(d_raw);
                float min = fp16_to_fp32(dmin_raw);
                const uint8_t *scales_packed = block + 4;
                const uint8_t *qs = block + 16;

                int32_t sumi[32];
                int32_t mins[32];
                for (int t = 0; t < nt; t++) { sumi[t] = 0; mins[t] = 0; }

                int is = 0;
                for (int sb = 0; sb < 8; sb += 2) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales_packed, &sc1, &m1);
                    get_scale_min_k4(is + 1, scales_packed, &sc2, &m2);
                    for (int c = 0; c < 2; c++) {
                        uint8x16_t qbits = vld1q_u8(qs + c * 16);
                        int8x16_t q_lo = vreinterpretq_s8_u8(vandq_u8(qbits, mask_0f));
                        int8x16_t q_hi = vreinterpretq_s8_u8(vshrq_n_u8(qbits, 4));
                        for (int t = 0; t < nt; t++) {
                            const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t0 + t);
                            int8x16_t xl = vld1q_s8(xb->qs + sb * 32 + c * 16);
                            int8x16_t xh = vld1q_s8(xb->qs + (sb + 1) * 32 + c * 16);
                            int32x4_t al = vdupq_n_s32(0), ah = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
                            al = vdotq_s32(al, q_lo, xl);
                            ah = vdotq_s32(ah, q_hi, xh);
#else
                            al = vpadalq_s16(al, vmull_s8(vget_low_s8(q_lo), vget_low_s8(xl)));
                            al = vpadalq_s16(al, vmull_s8(vget_high_s8(q_lo), vget_high_s8(xl)));
                            ah = vpadalq_s16(ah, vmull_s8(vget_low_s8(q_hi), vget_low_s8(xh)));
                            ah = vpadalq_s16(ah, vmull_s8(vget_high_s8(q_hi), vget_high_s8(xh)));
#endif
                            sumi[t] += vaddvq_s32(al) * (int32_t)sc1 + vaddvq_s32(ah) * (int32_t)sc2;
                        }
                    }
                    for (int t = 0; t < nt; t++) {
                        const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t0 + t);
                        mins[t] += (int32_t)m1 * ((int32_t)xb->bsums[sb * 2 + 0] + (int32_t)xb->bsums[sb * 2 + 1])
                                 + (int32_t)m2 * ((int32_t)xb->bsums[(sb + 1) * 2 + 0] + (int32_t)xb->bsums[(sb + 1) * 2 + 1]);
                    }
                    qs += 32;
                    is += 2;
                }
                for (int t = 0; t < nt; t++) {
                    float xd = qx_all[(size_t)b * n_tokens + (t0 + t)].d;
                    acc[t] += d * xd * (float)sumi[t] - min * xd * (float)mins[t];
                }
            }
            for (int t = 0; t < nt; t++) {
                out[(size_t)(t0 + t) * total_rows + i] = acc[t];
            }
        }
    }
#else
    for (int i = row_start; i < row_end; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
        for (int t = 0; t < n_tokens; t++) {
            float sum = 0.0f;
            for (int b = 0; b < blocks_per_row; b++) {
                const uint8_t *block = row_ptr + (size_t)b * Q4_K_BLOCK_SIZE;
                uint16_t d_raw, dmin_raw;
                memcpy(&d_raw, block, 2);
                memcpy(&dmin_raw, block + 2, 2);
                float d = fp16_to_fp32(d_raw);
                float min = fp16_to_fp32(dmin_raw);
                const uint8_t *scales_packed = block + 4;
                const uint8_t *qs = block + 16;
                const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t;
                int32_t sumi = 0, mins = 0;
                int is = 0;
                for (int sb = 0; sb < 8; sb += 2) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales_packed, &sc1, &m1);
                    get_scale_min_k4(is + 1, scales_packed, &sc2, &m2);
                    int32_t s1 = 0, s2 = 0;
                    for (int l = 0; l < 32; l++) {
                        s1 += (int32_t)(qs[l] & 0x0F) * (int32_t)xb->qs[sb * 32 + l];
                        s2 += (int32_t)(qs[l] >> 4) * (int32_t)xb->qs[(sb + 1) * 32 + l];
                    }
                    sumi += s1 * (int32_t)sc1 + s2 * (int32_t)sc2;
                    mins += (int32_t)m1 * ((int32_t)xb->bsums[sb * 2 + 0] + (int32_t)xb->bsums[sb * 2 + 1])
                          + (int32_t)m2 * ((int32_t)xb->bsums[(sb + 1) * 2 + 0] + (int32_t)xb->bsums[(sb + 1) * 2 + 1]);
                    qs += 32;
                    is += 2;
                }
                sum += d * xb->d * (float)sumi - min * xb->d * (float)mins;
            }
            out[(size_t)t * total_rows + i] = sum;
        }
    }
#endif
}

static inline void q4k_matmul_batch(float *out, const uint8_t *weight_data, const float *vecs,
                                    int n_tokens, int rows, int cols) {
    if (n_tokens <= 1) {
        if (n_tokens == 1) q4k_matvec(out, weight_data, vecs, rows, cols);
        return;
    }
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
    LilaQ8KBlock *qx_all = lila_q8k_alloc((size_t)n_tokens * blocks_per_row);
    if (qx_all) {
        for (int t = 0; t < n_tokens; t++) {
            quantize_vec_q8k_strided(qx_all + t, n_tokens, vecs + (size_t)t * cols, cols);
        }
        #pragma omp parallel for schedule(static) if(rows >= 16)
        for (int i = 0; i < rows; i++) {
            q4k_matmul_batch_q8k_range(out, weight_data, qx_all, n_tokens, i, i + 1, rows, blocks_per_row);
        }
        free(qx_all);
        return;
    }
    for (int t = 0; t < n_tokens; t++) {
        q4k_matvec(out + (size_t)t * rows, weight_data, vecs + (size_t)t * cols, rows, cols);
    }
}

#if defined(__AVX2__)
static inline void lila_q6k_unpack_row_avx2(const uint8_t *row_ptr, int bpr,
                                            uint8_t *u_out, __m256i *vsc_out,
                                            __m256i *vsc16_out, float *d_out) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    for (int b = 0; b < bpr; b++) {
        const uint8_t *b0 = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        uint16_t dr0;
        memcpy(&dr0, b0 + 208, 2);
        d_out[b] = fp16_to_fp32(dr0);
        const int8_t *sc = (const int8_t *)(b0 + 192);
        vsc16_out[b] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        for (int sb = 0; sb < 8; sb++) {
            vsc_out[b * 8 + sb] = _mm256_set_m128i(
                _mm_set1_epi16((int16_t)sc[sb * 2 + 1]),
                _mm_set1_epi16((int16_t)sc[sb * 2 + 0]));
        }
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql0_h = b0 + half * 64, *qh0_h = b0 + 128 + half * 32;
            __m256i ql0a = _mm256_loadu_si256((const __m256i *)(ql0_h + 0));
            __m256i ql0b = _mm256_loadu_si256((const __m256i *)(ql0_h + 32));
            __m256i qh0  = _mm256_loadu_si256((const __m256i *)qh0_h);
            uint8_t *dst0 = u_out + b * 256 + half * 128;
            _mm256_store_si256((__m256i *)(dst0 + 0),  _mm256_or_si256(_mm256_and_si256(ql0a, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask_03), 4)));
            _mm256_store_si256((__m256i *)(dst0 + 32), _mm256_or_si256(_mm256_and_si256(ql0b, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_03), 4)));
            _mm256_store_si256((__m256i *)(dst0 + 64), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0a, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask_03), 4)));
            _mm256_store_si256((__m256i *)(dst0 + 96), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0b, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask_03), 4)));
        }
    }
}
#endif

/*
 * Batched Q6_K x Q8_K matrix-matrix multiply for fast prefill.
 * vecs: [n_tokens, cols], out: [n_tokens, rows]
 * Unpacks each Q6_K block ONCE and accumulates 4 tokens in YMM registers.
 */
#if defined(__AVX2__)
LILA_ALWAYS_INLINE void lila_q6k_2xK_reg_avx2(
    const uint8_t *row_ptr0, const uint8_t *row_ptr1,
    const LilaQ8KBlock *qx_all, int n_tokens, int t0, int k_cnt,
    int blocks_per_row, float * const out_ptrs[4], int row_idx) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i shuf_q0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_q1 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_q2 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_q3 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);

    _Alignas(32) float sv[2][4][8] = {{{0}}};
    float bias[2][4] = {{0}};

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *b0 = row_ptr0 + (size_t)b * Q6_K_BLOCK_SIZE;
        const uint8_t *b1 = row_ptr1 + (size_t)b * Q6_K_BLOCK_SIZE;
        uint16_t d0_r, d1_r;
        memcpy(&d0_r, b0 + 208, 2);
        memcpy(&d1_r, b1 + 208, 2);
        float d0 = fp16_to_fp32(d0_r), d1 = fp16_to_fp32(d1_r);
        const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t0;

        __m256i sumi0[4], sumi1[4];
        int32_t sbias0[4], sbias1[4];
        for (int k = 0; k < k_cnt; k++) {
            sumi0[k] = _mm256_setzero_si256();
            sumi1[k] = _mm256_setzero_si256();
            sbias0[k] = 0;
            sbias1[k] = 0;
        }

        for (int half = 0; half < 2; half++) {
            const uint8_t *ql0_h = b0 + half * 64, *qh0_h = b0 + 128 + half * 32;
            const int8_t  *sc0_h = (const int8_t *)(b0 + 192) + half * 8;
            const uint8_t *ql1_h = b1 + half * 64, *qh1_h = b1 + 128 + half * 32;
            const int8_t  *sc1_h = (const int8_t *)(b1 + 192) + half * 8;
            int sb_base = half * 4;

            __m128i sc8_0 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc0_h));
            __m128i sc8_1 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc1_h));
            __m256i sc_b0 = _mm256_broadcastsi128_si256(sc8_0);
            __m256i sc_b1 = _mm256_broadcastsi128_si256(sc8_1);
            for (int k = 0; k < k_cnt; k++) {
                __m128i bs128 = _mm_loadu_si128((const __m128i *)(xb[k].bsums + sb_base * 2));
                sbias0[k] += lila_q6k_hsum_bsums_sse(sc8_0, bs128);
                sbias1[k] += lila_q6k_hsum_bsums_sse(sc8_1, bs128);
            }

            __m256i qh00 = _mm256_loadu_si256((const __m256i *)qh0_h);
            __m256i qh10 = _mm256_loadu_si256((const __m256i *)qh1_h);

            #define LILA_Q6_2XK_Q(Q, U0_EXPR, U1_EXPR, SHUF) do { \
                __m256i u0 = (U0_EXPR); \
                __m256i u1 = (U1_EXPR); \
                __m256i sv0_w = _mm256_shuffle_epi8(sc_b0, (SHUF)); \
                __m256i sv1_w = _mm256_shuffle_epi8(sc_b1, (SHUF)); \
                int qs_off = (sb_base + (Q)) * 32; \
                for (int k = 0; k < k_cnt; k++) { \
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xb[k].qs + qs_off)); \
                    sumi0[k] = _mm256_add_epi32(sumi0[k], _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv), sv0_w)); \
                    sumi1[k] = _mm256_add_epi32(sumi1[k], _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv), sv1_w)); \
                } \
            } while (0)

            {
                __m256i ql00 = _mm256_loadu_si256((const __m256i *)(ql0_h + 0));
                __m256i ql10 = _mm256_loadu_si256((const __m256i *)(ql1_h + 0));
                LILA_Q6_2XK_Q(0,
                    _mm256_or_si256(_mm256_and_si256(ql00, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh00, mask_03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql10, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh10, mask_03), 4)),
                    shuf_q0);
                LILA_Q6_2XK_Q(2,
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql00, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 4), mask_03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql10, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 4), mask_03), 4)),
                    shuf_q2);
            }
            {
                __m256i ql01 = _mm256_loadu_si256((const __m256i *)(ql0_h + 32));
                __m256i ql11 = _mm256_loadu_si256((const __m256i *)(ql1_h + 32));
                LILA_Q6_2XK_Q(1,
                    _mm256_or_si256(_mm256_and_si256(ql01, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 2), mask_03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql11, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 2), mask_03), 4)),
                    shuf_q1);
                LILA_Q6_2XK_Q(3,
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql01, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh00, 6), mask_03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql11, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh10, 6), mask_03), 4)),
                    shuf_q3);
            }
            #undef LILA_Q6_2XK_Q
        }

        for (int k = 0; k < k_cnt; k++) {
            float dxd0 = d0 * xb[k].d, dxd1 = d1 * xb[k].d;
            __m256 s0 = _mm256_load_ps(sv[0][k]);
            __m256 s1 = _mm256_load_ps(sv[1][k]);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0[k]), _mm256_set1_ps(dxd0), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1[k]), _mm256_set1_ps(dxd1), s1);
            _mm256_store_ps(sv[0][k], s0);
            _mm256_store_ps(sv[1][k], s1);
            bias[0][k] += 32.0f * dxd0 * (float)sbias0[k];
            bias[1][k] += 32.0f * dxd1 * (float)sbias1[k];
        }
    }
    for (int k = 0; k < k_cnt; k++) {
        out_ptrs[k][row_idx + 0] = lila_hsum_f32_avx2(_mm256_load_ps(sv[0][k])) - bias[0][k];
        out_ptrs[k][row_idx + 1] = lila_hsum_f32_avx2(_mm256_load_ps(sv[1][k])) - bias[1][k];
    }
}

LILA_ALWAYS_INLINE void lila_q6k_1xK_reg_avx2(
    const uint8_t *row_ptr, const LilaQ8KBlock *qx_all,
    int n_tokens, int t0, int k_cnt,
    int blocks_per_row, float * const out_ptrs[4], int row_idx) {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i shuf_q0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_q1 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_q2 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_q3 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);

    __m256 sum_vec[4];
    float bias[4] = {0};
    for (int k = 0; k < k_cnt; k++) sum_vec[k] = _mm256_setzero_ps();

    for (int b = 0; b < blocks_per_row; b++) {
        const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        uint16_t d_raw;
        memcpy(&d_raw, block + 208, 2);
        float d = fp16_to_fp32(d_raw);
        const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t0;

        __m256i sumi[4];
        int32_t sbias[4];
        for (int k = 0; k < k_cnt; k++) {
            sumi[k] = _mm256_setzero_si256();
            sbias[k] = 0;
        }

        for (int half = 0; half < 2; half++) {
            const uint8_t *ql_h = block + half * 64, *qh_h = block + 128 + half * 32;
            const int8_t  *sc_h = (const int8_t *)(block + 192) + half * 8;
            int sb_base = half * 4;

            __m128i sc8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc_h));
            __m256i sc_b = _mm256_broadcastsi128_si256(sc8);
            for (int k = 0; k < k_cnt; k++) {
                __m128i bs128 = _mm_loadu_si128((const __m128i *)(xb[k].bsums + sb_base * 2));
                sbias[k] += lila_q6k_hsum_bsums_sse(sc8, bs128);
            }

            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql_h + 0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql_h + 32));
            __m256i qh0 = _mm256_loadu_si256((const __m256i *)qh_h);

            #define LILA_Q6_1XK_Q(Q, U_EXPR, SHUF) do { \
                __m256i u = (U_EXPR); \
                __m256i sv_w = _mm256_shuffle_epi8(sc_b, (SHUF)); \
                int qs_off = (sb_base + (Q)) * 32; \
                for (int k = 0; k < k_cnt; k++) { \
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xb[k].qs + qs_off)); \
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(u, xv), sv_w)); \
                } \
            } while (0)
            LILA_Q6_1XK_Q(0, _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask_03), 4)), shuf_q0);
            LILA_Q6_1XK_Q(1, _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_03), 4)), shuf_q1);
            LILA_Q6_1XK_Q(2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask_03), 4)), shuf_q2);
            LILA_Q6_1XK_Q(3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask_03), 4)), shuf_q3);
            #undef LILA_Q6_1XK_Q
        }

        for (int k = 0; k < k_cnt; k++) {
            float xd = d * xb[k].d;
            sum_vec[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[k]), _mm256_set1_ps(xd), sum_vec[k]);
            bias[k] += 32.0f * xd * (float)sbias[k];
        }
    }
    for (int k = 0; k < k_cnt; k++) {
        out_ptrs[k][row_idx] = lila_hsum_f32_avx2(sum_vec[k]) - bias[k];
    }
}
#endif

/*
 * Batched Q6_K x Q8_K matrix-matrix multiply for fast prefill.
 * vecs: [n_tokens, cols], out: [n_tokens, rows]
 * Unpacks each Q6_K block ONCE and accumulates 4 tokens in YMM registers.
 */
static inline void q6k_matmul_batch_q8k_range(float *out, const uint8_t *weight_data,
                                              const LilaQ8KBlock *qx_all,
                                              int n_tokens, int row_start, int row_end,
                                              int total_rows, int blocks_per_row) {
    const size_t row_bytes = (size_t)blocks_per_row * Q6_K_BLOCK_SIZE;
#if defined(__AVX2__)
    if (n_tokens >= 16 && blocks_per_row <= 16) {
        const int T_CHUNK = (blocks_per_row <= 4) ? 128 : ((blocks_per_row <= 8) ? 64 : 32);
        _Alignas(32) uint8_t u0[16 * 256];
        _Alignas(32) uint8_t u1[16 * 256];
        _Alignas(32) __m256i vsc0_arr[16 * 8];
        _Alignas(32) __m256i vsc1_arr[16 * 8];
        _Alignas(32) __m256i vsc16_0_arr[16];
        _Alignas(32) __m256i vsc16_1_arr[16];
        float d0_arr[16], d1_arr[16];
        _Alignas(32) float tile_out[8][128];

        for (int t_chunk = 0; t_chunk < n_tokens; t_chunk += T_CHUNK) {
            int nt = n_tokens - t_chunk;
            if (nt > T_CHUNK) nt = T_CHUNK;

            for (int i_tile = row_start; i_tile < row_end; i_tile += 8) {
                int r_cnt = row_end - i_tile;
                if (r_cnt > 8) r_cnt = 8;

                int r = 0;
                for (; r + 1 < r_cnt; r += 2) {
                    int i = i_tile + r;
                    const uint8_t *rp0 = weight_data + (size_t)i * row_bytes;
                    const uint8_t *rp1 = rp0 + row_bytes;
                    if (i + 3 < row_end) {
                        LILA_PREFETCH(rp0 + 2 * row_bytes);
                        LILA_PREFETCH(rp1 + 2 * row_bytes);
                        if (row_bytes > 256) {
                            LILA_PREFETCH(rp0 + 2 * row_bytes + 256);
                            LILA_PREFETCH(rp1 + 2 * row_bytes + 256);
                        }
                    }

                    lila_q6k_unpack_row_avx2(rp0, blocks_per_row, u0, vsc0_arr, vsc16_0_arr, d0_arr);
                    lila_q6k_unpack_row_avx2(rp1, blocks_per_row, u1, vsc1_arr, vsc16_1_arr, d1_arr);

                    int t0 = 0;
                    for (; t0 + 3 < nt; t0 += 4) {
                        __m256 sv00 = _mm256_setzero_ps(), sv01 = _mm256_setzero_ps();
                        __m256 sv02 = _mm256_setzero_ps(), sv03 = _mm256_setzero_ps();
                        __m256 sv10 = _mm256_setzero_ps(), sv11 = _mm256_setzero_ps();
                        __m256 sv12 = _mm256_setzero_ps(), sv13 = _mm256_setzero_ps();
                        float bias00 = 0.0f, bias01 = 0.0f, bias02 = 0.0f, bias03 = 0.0f;
                        float bias10 = 0.0f, bias11 = 0.0f, bias12 = 0.0f, bias13 = 0.0f;

                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb0 = qx_all + (size_t)b * n_tokens + (t_chunk + t0);
                            const LilaQ8KBlock *xb1 = xb0 + 1;
                            const LilaQ8KBlock *xb2 = xb0 + 2;
                            const LilaQ8KBlock *xb3 = xb0 + 3;

                            __m256i sum00 = _mm256_setzero_si256(), sum01 = _mm256_setzero_si256();
                            __m256i sum02 = _mm256_setzero_si256(), sum03 = _mm256_setzero_si256();
                            __m256i sum10 = _mm256_setzero_si256(), sum11 = _mm256_setzero_si256();
                            __m256i sum12 = _mm256_setzero_si256(), sum13 = _mm256_setzero_si256();

                            const uint8_t *ub0 = u0 + b * 256;
                            const uint8_t *ub1 = u1 + b * 256;
                            const __m256i *vsc0_b = vsc0_arr + b * 8;
                            const __m256i *vsc1_b = vsc1_arr + b * 8;

                            for (int sb = 0; sb < 8; sb++) {
                                int sb_off = sb * 32;
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb_off));
                                __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + sb_off));
                                __m256i vsc0 = vsc0_b[sb];
                                __m256i vsc1 = vsc1_b[sb];

                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb0->qs + sb_off));
                                sum00 = _mm256_add_epi32(sum00, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum10 = _mm256_add_epi32(sum10, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb1->qs + sb_off));
                                sum01 = _mm256_add_epi32(sum01, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum11 = _mm256_add_epi32(sum11, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb2->qs + sb_off));
                                sum02 = _mm256_add_epi32(sum02, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum12 = _mm256_add_epi32(sum12, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));

                                xv = _mm256_loadu_si256((const __m256i *)(xb3->qs + sb_off));
                                sum03 = _mm256_add_epi32(sum03, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0));
                                sum13 = _mm256_add_epi32(sum13, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1));
                            }

                            __m256i bs0 = _mm256_loadu_si256((const __m256i *)xb0->bsums);
                            __m256i bs1 = _mm256_loadu_si256((const __m256i *)xb1->bsums);
                            __m256i bs2 = _mm256_loadu_si256((const __m256i *)xb2->bsums);
                            __m256i bs3 = _mm256_loadu_si256((const __m256i *)xb3->bsums);

                            __m256i vsc16_0 = vsc16_0_arr[b], vsc16_1 = vsc16_1_arr[b];
                            int32_t s00 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0, bs0));
                            int32_t s01 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0, bs1));
                            int32_t s02 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0, bs2));
                            int32_t s03 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0, bs3));
                            int32_t s10 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_1, bs0));
                            int32_t s11 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_1, bs1));
                            int32_t s12 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_1, bs2));
                            int32_t s13 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_1, bs3));

                            float xd0 = xb0->d, xd1 = xb1->d, xd2 = xb2->d, xd3 = xb3->d;
                            float d0 = d0_arr[b], d1 = d1_arr[b];
                            float dxd00 = d0 * xd0, dxd01 = d0 * xd1, dxd02 = d0 * xd2, dxd03 = d0 * xd3;
                            float dxd10 = d1 * xd0, dxd11 = d1 * xd1, dxd12 = d1 * xd2, dxd13 = d1 * xd3;
                            sv00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum00), _mm256_set1_ps(dxd00), sv00);
                            sv01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum01), _mm256_set1_ps(dxd01), sv01);
                            sv02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum02), _mm256_set1_ps(dxd02), sv02);
                            sv03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum03), _mm256_set1_ps(dxd03), sv03);
                            sv10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum10), _mm256_set1_ps(dxd10), sv10);
                            sv11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum11), _mm256_set1_ps(dxd11), sv11);
                            sv12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum12), _mm256_set1_ps(dxd12), sv12);
                            sv13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum13), _mm256_set1_ps(dxd13), sv13);

                            bias00 += 32.0f * dxd00 * (float)s00; bias01 += 32.0f * dxd01 * (float)s01;
                            bias02 += 32.0f * dxd02 * (float)s02; bias03 += 32.0f * dxd03 * (float)s03;
                            bias10 += 32.0f * dxd10 * (float)s10; bias11 += 32.0f * dxd11 * (float)s11;
                            bias12 += 32.0f * dxd12 * (float)s12; bias13 += 32.0f * dxd13 * (float)s13;
                        }
                        tile_out[r + 0][t0 + 0] = lila_hsum_f32_avx2(sv00) - bias00;
                        tile_out[r + 0][t0 + 1] = lila_hsum_f32_avx2(sv01) - bias01;
                        tile_out[r + 0][t0 + 2] = lila_hsum_f32_avx2(sv02) - bias02;
                        tile_out[r + 0][t0 + 3] = lila_hsum_f32_avx2(sv03) - bias03;
                        tile_out[r + 1][t0 + 0] = lila_hsum_f32_avx2(sv10) - bias10;
                        tile_out[r + 1][t0 + 1] = lila_hsum_f32_avx2(sv11) - bias11;
                        tile_out[r + 1][t0 + 2] = lila_hsum_f32_avx2(sv12) - bias12;
                        tile_out[r + 1][t0 + 3] = lila_hsum_f32_avx2(sv13) - bias13;
                    }
                    for (int t = t0; t < nt; t++) {
                        __m256 sv0 = _mm256_setzero_ps(), sv1 = _mm256_setzero_ps();
                        float bias0 = 0.0f, bias1 = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t_chunk + t);
                            __m256i sumi0 = _mm256_setzero_si256(), sumi1 = _mm256_setzero_si256();
                            const uint8_t *ub0 = u0 + b * 256, *ub1 = u1 + b * 256;
                            const __m256i *vsc0_b = vsc0_arr + b * 8, *vsc1_b = vsc1_arr + b * 8;
                            for (int sb = 0; sb < 8; sb++) {
                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb * 32));
                                __m256i w1 = _mm256_load_si256((const __m256i *)(ub1 + sb * 32));
                                sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc0_b[sb]));
                                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), vsc1_b[sb]));
                            }
                            __m256i bs = _mm256_loadu_si256((const __m256i *)xb->bsums);
                            int32_t s0 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0_arr[b], bs));
                            int32_t s1 = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_1_arr[b], bs));
                            float dxd0 = d0_arr[b] * xb->d, dxd1 = d1_arr[b] * xb->d;
                            sv0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), _mm256_set1_ps(dxd0), sv0);
                            sv1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi1), _mm256_set1_ps(dxd1), sv1);
                            bias0 += 32.0f * dxd0 * (float)s0;
                            bias1 += 32.0f * dxd1 * (float)s1;
                        }
                        tile_out[r + 0][t] = lila_hsum_f32_avx2(sv0) - bias0;
                        tile_out[r + 1][t] = lila_hsum_f32_avx2(sv1) - bias1;
                    }
                }
                if (r < r_cnt) {
                    int i = i_tile + r;
                    lila_q6k_unpack_row_avx2(weight_data + (size_t)i * row_bytes, blocks_per_row,
                                             u0, vsc0_arr, vsc16_0_arr, d0_arr);
                    for (int t = 0; t < nt; t++) {
                        __m256 sum_vec = _mm256_setzero_ps();
                        float bias = 0.0f;
                        for (int b = 0; b < blocks_per_row; b++) {
                            const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t_chunk + t);
                            __m256i sumi = _mm256_setzero_si256();
                            const uint8_t *ub0 = u0 + b * 256;
                            const __m256i *vsc_b = vsc0_arr + b * 8;
                            for (int sb = 0; sb < 8; sb++) {
                                __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                                __m256i w0 = _mm256_load_si256((const __m256i *)(ub0 + sb * 32));
                                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), vsc_b[sb]));
                            }
                            int32_t s = lila_hsum_i32_avx2(_mm256_madd_epi16(vsc16_0_arr[b], _mm256_loadu_si256((const __m256i *)xb->bsums)));
                            float dxd = d0_arr[b] * xb->d;
                            sum_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(dxd), sum_vec);
                            bias += 32.0f * dxd * (float)s;
                        }
                        tile_out[r][t] = lila_hsum_f32_avx2(sum_vec) - bias;
                    }
                }

                for (int t = 0; t < nt; t++) {
                    float *dst = out + (size_t)(t_chunk + t) * total_rows + i_tile;
                    for (int r2 = 0; r2 < r_cnt; r2++) {
                        dst[r2] = tile_out[r2][t];
                    }
                }
            }
        }
        return;
    }

    const int T_TILE = 32;

    for (int t_tile = 0; t_tile < n_tokens; t_tile += T_TILE) {
        int t_end = t_tile + T_TILE;
        if (t_end > n_tokens) t_end = n_tokens;

        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t *row_ptr0 = weight_data + (size_t)i * row_bytes;
            const uint8_t *row_ptr1 = row_ptr0 + row_bytes;
            if (i + 3 < row_end) {
                LILA_PREFETCH(row_ptr0 + 2 * row_bytes);
                LILA_PREFETCH(row_ptr1 + 2 * row_bytes);
            }
            int t0 = t_tile;
            for (; t0 + 3 < t_end; t0 += 4) {
                float *out_ptrs[4] = {
                    out + (size_t)(t0 + 0) * total_rows,
                    out + (size_t)(t0 + 1) * total_rows,
                    out + (size_t)(t0 + 2) * total_rows,
                    out + (size_t)(t0 + 3) * total_rows
                };
                lila_q6k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 4,
                                      blocks_per_row, out_ptrs, i);
            }
            int rem = t_end - t0;
            if (rem > 0) {
                float *out_ptrs[4] = {
                    out + (size_t)(t0 + 0) * total_rows,
                    (rem > 1) ? out + (size_t)(t0 + 1) * total_rows : NULL,
                    (rem > 2) ? out + (size_t)(t0 + 2) * total_rows : NULL,
                    NULL
                };
                if (rem == 3) {
                    lila_q6k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 3,
                                          blocks_per_row, out_ptrs, i);
                } else if (rem == 2) {
                    lila_q6k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 2,
                                          blocks_per_row, out_ptrs, i);
                } else {
                    lila_q6k_2xK_reg_avx2(row_ptr0, row_ptr1, qx_all, n_tokens, t0, 1,
                                          blocks_per_row, out_ptrs, i);
                }
            }
        }
        for (; i < row_end; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            int t0 = t_tile;
            for (; t0 + 3 < t_end; t0 += 4) {
                float *out_ptrs[4] = {
                    out + (size_t)(t0 + 0) * total_rows,
                    out + (size_t)(t0 + 1) * total_rows,
                    out + (size_t)(t0 + 2) * total_rows,
                    out + (size_t)(t0 + 3) * total_rows
                };
                lila_q6k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 4,
                                      blocks_per_row, out_ptrs, i);
            }
            int rem = t_end - t0;
            if (rem > 0) {
                float *out_ptrs[4] = {
                    out + (size_t)(t0 + 0) * total_rows,
                    (rem > 1) ? out + (size_t)(t0 + 1) * total_rows : NULL,
                    (rem > 2) ? out + (size_t)(t0 + 2) * total_rows : NULL,
                    NULL
                };
                if (rem == 3) {
                    lila_q6k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 3,
                                          blocks_per_row, out_ptrs, i);
                } else if (rem == 2) {
                    lila_q6k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 2,
                                          blocks_per_row, out_ptrs, i);
                } else {
                    lila_q6k_1xK_reg_avx2(row_ptr, qx_all, n_tokens, t0, 1,
                                          blocks_per_row, out_ptrs, i);
                }
            }
        }
    }
#elif defined(__aarch64__)
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint8x16_t mask_03 = vdupq_n_u8(0x03);

    for (int i = row_start; i < row_end; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
        if (i + 2 < row_end) {
            LILA_PREFETCH(row_ptr + 2 * row_bytes);
        }
        for (int t0 = 0; t0 < n_tokens; t0 += 32) {
            int nt = n_tokens - t0;
            if (nt > 32) nt = 32;
            float acc[32];
            for (int t = 0; t < nt; t++) acc[t] = 0.0f;

            for (int b = 0; b < blocks_per_row; b++) {
                const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
                const uint8_t *ql = block;
                const uint8_t *qh = block + 128;
                const int8_t *scales = (const int8_t *)(block + 192);
                uint16_t d_raw;
                memcpy(&d_raw, block + 208, 2);
                float d = fp16_to_fp32(d_raw);

                int32_t sumi[32];
                int32_t sbias[32];
                for (int t = 0; t < nt; t++) { sumi[t] = 0; sbias[t] = 0; }

                for (int half = 0; half < 2; half++) {
                    const uint8_t *ql_h = ql + half * 64;
                    const uint8_t *qh_h = qh + half * 32;
                    const int8_t  *sc_h = scales + half * 8;
                    int sb_base = half * 4;
                    for (int c = 0; c < 2; c++) {
                        uint8x16_t ql0 = vld1q_u8(ql_h + c * 16);
                        uint8x16_t ql1 = vld1q_u8(ql_h + 32 + c * 16);
                        uint8x16_t qh0 = vld1q_u8(qh_h + c * 16);
                        int8x16_t us[4];
                        us[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask_0f), vshlq_n_u8(vandq_u8(qh0, mask_03), 4)));
                        us[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask_0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), mask_03), 4)));
                        us[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), mask_03), 4)));
                        us[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4)));
                        for (int q = 0; q < 4; q++) {
                            int sb = sb_base + q;
                            int sc_val = (int)sc_h[q * 2 + c];
                            for (int t = 0; t < nt; t++) {
                                const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + (t0 + t);
                                int8x16_t xv = vld1q_s8(xb->qs + sb * 32 + c * 16);
                                int32x4_t acc4 = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
                                acc4 = vdotq_s32(acc4, us[q], xv);
#else
                                acc4 = vpadalq_s16(acc4, vmull_s8(vget_low_s8(us[q]), vget_low_s8(xv)));
                                acc4 = vpadalq_s16(acc4, vmull_s8(vget_high_s8(us[q]), vget_high_s8(xv)));
#endif
                                sumi[t] += vaddvq_s32(acc4) * sc_val;
                                sbias[t] += sc_val * (int32_t)xb->bsums[sb * 2 + c];
                            }
                        }
                    }
                }
                for (int t = 0; t < nt; t++) {
                    float xd = d * qx_all[(size_t)b * n_tokens + (t0 + t)].d;
                    acc[t] += xd * (float)(sumi[t] - 32 * sbias[t]);
                }
            }
            for (int t = 0; t < nt; t++) {
                out[(size_t)(t0 + t) * total_rows + i] = acc[t];
            }
        }
    }
#else
    for (int i = row_start; i < row_end; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
        for (int t = 0; t < n_tokens; t++) {
            /* Note: qx_all is strided by n_tokens across blocks in batch mode */
            float sum = 0.0f;
            for (int b = 0; b < blocks_per_row; b++) {
                sum += q6k_dot_q8k_simd(row_ptr + (size_t)b * Q6_K_BLOCK_SIZE, qx_all + (size_t)b * n_tokens + t, 1);
            }
            out[(size_t)t * total_rows + i] = sum;
        }
    }
#endif
}

/*
 * Split-output batched Q6_K x Q8_K for speculative verification (1 <= n_tokens <= 4):
 * writes t=0 directly to out0[row_start..row_end) and t=1..n_tokens-1 to out_rest[(t-1)*total_rows + i].
 */
static inline void q6k_matmul_batch_q8k_split_range(float *out0, float *out_rest,
                                                    const uint8_t *weight_data,
                                                    const LilaQ8KBlock *qx_all,
                                                    int n_tokens, int row_start, int row_end,
                                                    int total_rows, int blocks_per_row) {
    const size_t row_bytes = (size_t)blocks_per_row * Q6_K_BLOCK_SIZE;
    float *out_ptrs[4] = {
        out0,
        (n_tokens > 1 && out_rest) ? out_rest + (size_t)0 * total_rows : NULL,
        (n_tokens > 2 && out_rest) ? out_rest + (size_t)1 * total_rows : NULL,
        (n_tokens > 3 && out_rest) ? out_rest + (size_t)2 * total_rows : NULL
    };
#if defined(__AVX2__)
    if (n_tokens >= 1 && n_tokens <= 4) {
        int i = row_start;
        for (; i + 1 < row_end; i += 2) {
            const uint8_t *rp0 = weight_data + (size_t)i * row_bytes;
            const uint8_t *rp1 = rp0 + row_bytes;
            if (i + 3 < row_end) {
                LILA_PREFETCH(rp0 + 2 * row_bytes);
                LILA_PREFETCH(rp1 + 2 * row_bytes);
            }
            if (n_tokens == 4) {
                lila_q6k_2xK_reg_avx2(rp0, rp1, qx_all, n_tokens, 0, 4, blocks_per_row, out_ptrs, i);
            } else if (n_tokens == 3) {
                lila_q6k_2xK_reg_avx2(rp0, rp1, qx_all, n_tokens, 0, 3, blocks_per_row, out_ptrs, i);
            } else if (n_tokens == 2) {
                lila_q6k_2xK_reg_avx2(rp0, rp1, qx_all, n_tokens, 0, 2, blocks_per_row, out_ptrs, i);
            } else {
                lila_q6k_2xK_reg_avx2(rp0, rp1, qx_all, n_tokens, 0, 1, blocks_per_row, out_ptrs, i);
            }
        }
        for (; i < row_end; i++) {
            const uint8_t *rp = weight_data + (size_t)i * row_bytes;
            if (n_tokens == 4) {
                lila_q6k_1xK_reg_avx2(rp, qx_all, n_tokens, 0, 4, blocks_per_row, out_ptrs, i);
            } else if (n_tokens == 3) {
                lila_q6k_1xK_reg_avx2(rp, qx_all, n_tokens, 0, 3, blocks_per_row, out_ptrs, i);
            } else if (n_tokens == 2) {
                lila_q6k_1xK_reg_avx2(rp, qx_all, n_tokens, 0, 2, blocks_per_row, out_ptrs, i);
            } else {
                lila_q6k_1xK_reg_avx2(rp, qx_all, n_tokens, 0, 1, blocks_per_row, out_ptrs, i);
            }
        }
        return;
    }
#endif
    for (int i = row_start; i < row_end; i++) {
        const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
        for (int t = 0; t < n_tokens && t < 4; t++) {
            float sum = 0.0f;
            for (int b = 0; b < blocks_per_row; b++) {
                sum += q6k_dot_q8k_simd(row_ptr + (size_t)b * Q6_K_BLOCK_SIZE, qx_all + (size_t)b * n_tokens + t, 1);
            }
            if (out_ptrs[t]) out_ptrs[t][i] = sum;
        }
    }
}

static inline void q6k_matmul_batch(float *out, const uint8_t *weight_data, const float *vecs,
                                    int n_tokens, int rows, int cols) {
    if (n_tokens <= 1) {
        if (n_tokens == 1) q6k_matvec(out, weight_data, vecs, rows, cols);
        return;
    }
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
    LilaQ8KBlock *qx_all = lila_q8k_alloc((size_t)n_tokens * blocks_per_row);
    if (qx_all) {
        for (int t = 0; t < n_tokens; t++) {
            quantize_vec_q8k_strided(qx_all + t, n_tokens, vecs + (size_t)t * cols, cols);
        }
        #pragma omp parallel for schedule(static) if(rows >= 16)
        for (int i = 0; i < rows; i++) {
            q6k_matmul_batch_q8k_range(out, weight_data, qx_all, n_tokens, i, i + 1, rows, blocks_per_row);
        }
        free(qx_all);
        return;
    }
    for (int t = 0; t < n_tokens; t++) {
        q6k_matvec(out + (size_t)t * rows, weight_data, vecs + (size_t)t * cols, rows, cols);
    }
}

/*
 * Pre-unpacked Q6_K block for ASI_TENSOR_LAYOUT_AVX2_REPACK (288 bytes per 256 weights).
 * Eliminates runtime ql/qh nibble & 2-bit unpacking on the 248k-row LM head and projections.
 */
typedef struct {
    uint8_t u6[256];
    int8_t  scales[16];
    float   d;
    uint8_t pad[12];
} LilaQ6KRepackedBlock;

static inline void dequant_q6k_repacked_row(float *out, const uint8_t *row_data, int hidden_size) {
    int n_blocks = (hidden_size + 255) / 256;
    for (int b = 0; b < n_blocks; b++) {
        const LilaQ6KRepackedBlock *blk = (const LilaQ6KRepackedBlock *)(row_data + (size_t)b * sizeof(LilaQ6KRepackedBlock));
        float d = blk->d;
        int base = b * 256;
        int avail = hidden_size - base;
        if (avail > 256) avail = 256;
        for (int j = 0; j < avail; j++) {
            out[base + j] = d * (float)blk->scales[j >> 4] * (float)((int)blk->u6[j] - 32);
        }
    }
}

static inline void q6k_repacked_matvec(float *out, const uint8_t *weight_data, const float *vec,
                                       int rows, int cols) {
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
#if defined(__AVX2__)
    LilaQ8KBlock stack_qx[64];
    LilaQ8KBlock *qx = (blocks_per_row <= 64)
        ? stack_qx
        : lila_q8k_alloc((size_t)blocks_per_row);
    if (qx) {
        quantize_vec_q8k(qx, vec, cols);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t row_bytes = (size_t)blocks_per_row * sizeof(LilaQ6KRepackedBlock);
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int i = 0; i < rows; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            if (i + 2 < rows) {
                _mm_prefetch((const char *)(row_ptr + 2 * row_bytes), _MM_HINT_T0);
                _mm_prefetch((const char *)(row_ptr + 2 * row_bytes + 128), _MM_HINT_T0);
            }
            __m256 sum_vec = _mm256_setzero_ps();
            float bias = 0.0f;
            for (int b = 0; b < blocks_per_row; b++) {
                const LilaQ6KRepackedBlock *blk = (const LilaQ6KRepackedBlock *)(row_ptr + (size_t)b * sizeof(LilaQ6KRepackedBlock));
                const LilaQ8KBlock *xb = &qx[b];
                float d = blk->d;
                for (int sb = 0; sb < 8; sb++) {
                    __m256i uv = _mm256_loadu_si256((const __m256i *)(blk->u6 + sb * 32));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                    __m256i prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, xv), ones16);
                    float xd = xb->d;
                    float sc0 = d * (float)blk->scales[sb * 2 + 0] * xd;
                    float sc1 = d * (float)blk->scales[sb * 2 + 1] * xd;
                    sum_vec = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(prod32),
                        _mm256_set_ps(sc1, sc1, sc1, sc1, sc0, sc0, sc0, sc0),
                        sum_vec);
                    bias += 32.0f * (sc0 * (float)xb->bsums[sb * 2 + 0] + sc1 * (float)xb->bsums[sb * 2 + 1]);
                }
            }
            out[i] = lila_hsum_f32_avx2(sum_vec) - bias;
        }
        if (qx != stack_qx) free(qx);
        return;
    }
#endif
    (void)out; (void)weight_data; (void)vec; (void)rows; (void)cols; (void)blocks_per_row;
}

static inline void q6k_repacked_matmul_batch(float *out, const uint8_t *weight_data, const float *vecs,
                                             int n_tokens, int rows, int cols) {
    if (n_tokens <= 1) {
        if (n_tokens == 1) q6k_repacked_matvec(out, weight_data, vecs, rows, cols);
        return;
    }
#if defined(__AVX2__)
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
    LilaQ8KBlock *qx_all = lila_q8k_alloc((size_t)n_tokens * blocks_per_row);
    if (qx_all) {
        for (int t = 0; t < n_tokens; t++) {
            quantize_vec_q8k_strided(qx_all + t, n_tokens, vecs + (size_t)t * cols, cols);
        }
        const __m256i ones16 = _mm256_set1_epi16(1);
        const size_t row_bytes = (size_t)blocks_per_row * sizeof(LilaQ6KRepackedBlock);
        #pragma omp parallel for schedule(static) if(rows >= 16)
        for (int i = 0; i < rows; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            int t = 0;
            for (; t + 3 < n_tokens; t += 4) {
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;
                for (int b = 0; b < blocks_per_row; b++) {
                    const LilaQ6KRepackedBlock *blk = (const LilaQ6KRepackedBlock *)(row_ptr + (size_t)b * sizeof(LilaQ6KRepackedBlock));
                    float d = blk->d;
                    const LilaQ8KBlock *xb0 = qx_all + (size_t)b * n_tokens + (t + 0);
                    const LilaQ8KBlock *xb1 = qx_all + (size_t)b * n_tokens + (t + 1);
                    const LilaQ8KBlock *xb2 = qx_all + (size_t)b * n_tokens + (t + 2);
                    const LilaQ8KBlock *xb3 = qx_all + (size_t)b * n_tokens + (t + 3);
                    for (int sb = 0; sb < 8; sb++) {
                        __m256i uv = _mm256_loadu_si256((const __m256i *)(blk->u6 + sb * 32));
                        float dsc0 = d * (float)blk->scales[sb * 2 + 0];
                        float dsc1 = d * (float)blk->scales[sb * 2 + 1];
                        #define LILA_Q6R_TSTEP(ACC, BIAS, XB) do { \
                            __m256i xv = _mm256_loadu_si256((const __m256i *)((XB)->qs + sb * 32)); \
                            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, xv), ones16); \
                            float xd = (XB)->d, s0 = dsc0 * xd, s1 = dsc1 * xd; \
                            (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0), (ACC)); \
                            (BIAS) += 32.0f * (s0 * (float)(XB)->bsums[sb * 2 + 0] + s1 * (float)(XB)->bsums[sb * 2 + 1]); \
                        } while (0)
                        LILA_Q6R_TSTEP(acc0, bias0, xb0);
                        LILA_Q6R_TSTEP(acc1, bias1, xb1);
                        LILA_Q6R_TSTEP(acc2, bias2, xb2);
                        LILA_Q6R_TSTEP(acc3, bias3, xb3);
                        #undef LILA_Q6R_TSTEP
                    }
                }
                out[(size_t)(t + 0) * rows + i] = lila_hsum_f32_avx2(acc0) - bias0;
                out[(size_t)(t + 1) * rows + i] = lila_hsum_f32_avx2(acc1) - bias1;
                out[(size_t)(t + 2) * rows + i] = lila_hsum_f32_avx2(acc2) - bias2;
                out[(size_t)(t + 3) * rows + i] = lila_hsum_f32_avx2(acc3) - bias3;
            }
            for (; t < n_tokens; t++) {
                __m256 acc = _mm256_setzero_ps();
                float bias = 0.0f;
                for (int b = 0; b < blocks_per_row; b++) {
                    const LilaQ6KRepackedBlock *blk = (const LilaQ6KRepackedBlock *)(row_ptr + (size_t)b * sizeof(LilaQ6KRepackedBlock));
                    const LilaQ8KBlock *xb = qx_all + (size_t)b * n_tokens + t;
                    float d = blk->d;
                    for (int sb = 0; sb < 8; sb++) {
                        __m256i uv = _mm256_loadu_si256((const __m256i *)(blk->u6 + sb * 32));
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(xb->qs + sb * 32));
                        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, xv), ones16);
                        float xd = xb->d, s0 = d * (float)blk->scales[sb * 2 + 0] * xd, s1 = d * (float)blk->scales[sb * 2 + 1] * xd;
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set_ps(s1, s1, s1, s1, s0, s0, s0, s0), acc);
                        bias += 32.0f * (s0 * (float)xb->bsums[sb * 2 + 0] + s1 * (float)xb->bsums[sb * 2 + 1]);
                    }
                }
                out[(size_t)t * rows + i] = lila_hsum_f32_avx2(acc) - bias;
            }
        }
        free(qx_all);
        return;
    }
#endif
    (void)out; (void)weight_data; (void)vecs; (void)n_tokens; (void)rows; (void)cols;
}

/*
 * Exact FP32-activation reference dot product helpers (LILA_ASI_FP32_REF=1).
 * Dequantizes weight blocks to FP32 and accumulates against FP32 activations
 * identically for single-token matvec and batched matmul (bit-exact parity).
 */
static inline void dequant_q6k_repacked_block(float *out, const LilaQ6KRepackedBlock *blk) {
    float d = blk->d;
    for (int j = 0; j < QK_K; j++) {
        out[j] = d * (float)blk->scales[j >> 4] * (float)((int)blk->u6[j] - 32);
    }
}

static inline float lila_fp32_dot_slice(const float *w, const float *x, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 15 < n; j += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_loadu_ps(x + j + 8), acc1);
    }
    for (; j + 7 < n; j += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), acc0);
    }
    float s = lila_hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
    for (; j < n; j++) s += w[j] * x[j];
    return s;
#else
    float s = 0.0f;
    for (int j = 0; j < n; j++) s += w[j] * x[j];
    return s;
#endif
}



#ifndef ASI_SPEC_MAX_BATCH_16YMM
#define ASI_SPEC_MAX_BATCH_16YMM 3
#endif

static inline void lila_prefetch_row(const uint8_t *p, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64u) {
        __builtin_prefetch(p + off, 0, 1);
    }
}


static inline float lila_rmsnorm_inv_rms(const float *x, int cols, float eps) {
    double ss = 0.0;
    for (int i = 0; i < cols; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    return 1.0f / sqrtf((float)(ss / (double)cols) + eps);
}

static inline void dequant_q4_0_block(float *out, const uint8_t *blk) {
    uint16_t d16;
    memcpy(&d16, blk, 2);
    float d = fp16_to_fp32(d16);
    const uint8_t *qs = blk + 2;
    for (int i = 0; i < 16; ++i) {
        uint8_t b = qs[i];
        out[i]      = (float)((int)(b & 0x0Fu) - 8) * d;
        out[i + 16] = (float)((int)(b >> 4)    - 8) * d;
    }
}


#ifndef Q4_REPACK_GROUP_SIZE
#define ASI_QUANT_ID_Q4_REPACK 100u
#define Q4_REPACK_GROUP_SIZE   64
#define Q4_REPACK_BLOCK_SIZE   34
typedef struct {
    _Alignas(32) int8_t qs[64];
    float d;
    float bias;
    uint8_t _pad[24];
} LilaQ8_64Block;
static inline LilaQ8_64Block *lila_q8_64_alloc(size_t n) { return n ? (LilaQ8_64Block *)calloc(n, sizeof(LilaQ8_64Block)) : NULL; }
static inline void lila_q8_64_free(void *p) { free(p); }

static inline void lila_rmsnorm_quantize_q8k(LilaQ8KBlock *dst, const float *x, const float *nw, int cols, float eps) {
    float inv = lila_rmsnorm_inv_rms(x, cols, eps);
    float *tmp = (float *)malloc((size_t)cols * sizeof(float));
    for (int i = 0; i < cols; ++i) tmp[i] = x[i] * inv * (nw ? nw[i] : 1.0f);
    quantize_vec_q8k(dst, tmp, cols);
    free(tmp);
}

static inline void lila_rmsnorm_quantize_q8_64(LilaQ8_64Block *d, const float *x, const float *nw, int c, float e) { (void)d;(void)x;(void)nw;(void)c;(void)e; }
static inline void quantize_vec_q8_64(LilaQ8_64Block *dst, const float *x, int cols) { (void)dst; (void)x; (void)cols; }
static inline void quantize_vec_q8_64_strided(LilaQ8_64Block *dst, int stride, const float *x, int cols) { (void)dst; (void)stride; (void)x; (void)cols; }
static inline void q4_repack_matvec_range(float *o, const uint8_t *w, const LilaQ8_64Block *qx, int s, int e, int nb) { (void)o; (void)w; (void)qx; (void)s; (void)e; (void)nb; }
static inline void q4_repack_col_major_matvec_range(float *o, const uint8_t *w, const float *x, int s, int e, int r, int c, void *u, int c2) { (void)o; (void)w; (void)x; (void)s; (void)e; (void)r; (void)c; (void)u; (void)c2; }
static inline void q4_repack_matmul_batch_q8_range(float *o, const uint8_t *w, const LilaQ8_64Block *qx, int B, int s, int e, int r, int nb) { (void)o; (void)w; (void)qx; (void)B; (void)s; (void)e; (void)r; (void)nb; }
#endif

#ifndef ASI_QUANT_ID_Q4_0X2
#define ASI_QUANT_ID_Q4_0X2       102u
#define Q4_0X2_GROUP_SIZE         64
#define Q4_0X2_BLOCK_SIZE         36
#endif

typedef struct {
    uint16_t d0;
    uint16_t d1;
    uint8_t  qs[32]; /* qs[0..15] = blk0.qs[0..15], qs[16..31] = blk1.qs[0..15] */
} LilaQ4_0x2Block;

typedef struct {
    _Alignas(32) int8_t qs_lo[32]; /* qs_lo[0..15]=q0[0..15],  qs_lo[16..31]=q1[0..15] */
    int8_t qs_hi[32];              /* qs_hi[0..15]=q0[16..31], qs_hi[16..31]=q1[16..31] */
    float d0;
    float d1;
    float bias0;     /* -8.0f * d0 * sum(q0[0..31]) */
    float bias1;     /* -8.0f * d1 * sum(q1[0..31]) */
    uint8_t _pad[16];/* pad to 96 bytes so qs_lo/qs_hi stay 32-byte aligned across arrays */
} LilaQ8_32x2Block;

static inline LilaQ8_32x2Block *lila_q8_32x2_alloc(size_t n) {
    if (n == 0) return NULL;
#if defined(_WIN32)
    return (LilaQ8_32x2Block *)_aligned_malloc(n * sizeof(LilaQ8_32x2Block), 32);
#else
    return (LilaQ8_32x2Block *)aligned_alloc(32, n * sizeof(LilaQ8_32x2Block));
#endif
}

static inline void lila_q8_32x2_free(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

static inline void dequant_q4_0x2_block(float *out, const uint8_t *block) {
    uint16_t d0_raw, d1_raw;
    memcpy(&d0_raw, block + 0, 2);
    memcpy(&d1_raw, block + 2, 2);
    float d0 = fp16_to_fp32(d0_raw);
    float d1 = fp16_to_fp32(d1_raw);
    const uint8_t *qs0 = block + 4;
    const uint8_t *qs1 = block + 20;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d0 * (float)((int)(qs0[j] & 0x0Fu) - 8);
        out[j + 16] = d0 * (float)((int)(qs0[j] >> 4)    - 8);
        out[j + 32] = d1 * (float)((int)(qs1[j] & 0x0Fu) - 8);
        out[j + 48] = d1 * (float)((int)(qs1[j] >> 4)    - 8);
    }
}

static inline void dequant_q4_0x2_row(float *out, const uint8_t *row_data, int cols) {
    int n_blocks = (cols + Q4_0X2_GROUP_SIZE - 1) / Q4_0X2_GROUP_SIZE;
    float tmp[Q4_0X2_GROUP_SIZE];
    for (int b = 0; b < n_blocks; ++b) {
        int base = b * Q4_0X2_GROUP_SIZE;
        int avail = cols - base;
        if (avail >= Q4_0X2_GROUP_SIZE) {
            dequant_q4_0x2_block(out + base, row_data + (size_t)b * Q4_0X2_BLOCK_SIZE);
        } else {
            dequant_q4_0x2_block(tmp, row_data + (size_t)b * Q4_0X2_BLOCK_SIZE);
            memcpy(out + base, tmp, (size_t)avail * sizeof(float));
        }
    }
}

/* =========================================================================
 * Lossless SIMD Q4_0x2 (36 B / 64 weights = 2x 18 B Q4_0 blocks, group=32)
 * ========================================================================= */
static inline void quantize_vec_q8_32x2_strided(LilaQ8_32x2Block *dst, int dst_stride, const float *vec, int cols) {
    int n_blk = (cols + Q4_0X2_GROUP_SIZE - 1) / Q4_0X2_GROUP_SIZE;
    int use_avx2 = 0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    use_avx2 = asi_cpu_has_avx2_fma_f16c();
#endif
    for (int b = 0; b < n_blk; ++b) {
        LilaQ8_32x2Block *out_b = dst + (size_t)b * (size_t)dst_stride;
        int base = b * Q4_0X2_GROUP_SIZE;
        int avail = cols - base;
        if (avail > Q4_0X2_GROUP_SIZE) avail = Q4_0X2_GROUP_SIZE;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        if (use_avx2 && avail == Q4_0X2_GROUP_SIZE) {
            const __m256 sign_mask = _mm256_set1_ps(-0.0f);
            const __m128i ones8 = _mm_set1_epi8(1);
            const __m128i ones16_128 = _mm_set1_epi16(1);
            for (int sb = 0; sb < 2; ++sb) {
                const float *sp = vec + base + sb * 32;
                __m256 v0 = _mm256_loadu_ps(sp + 0);
                __m256 v1 = _mm256_loadu_ps(sp + 8);
                __m256 v2 = _mm256_loadu_ps(sp + 16);
                __m256 v3 = _mm256_loadu_ps(sp + 24);
                __m256 vmax = _mm256_max_ps(
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3)));
                __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                float amax = _mm_cvtss_f32(m128);
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                __m256 vid = _mm256_set1_ps(id);
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                __m128i qlo = _mm256_castsi256_si128(q8);
                __m128i qhi = _mm256_extracti128_si256(q8, 1);
                _mm_store_si128((__m128i *)(out_b->qs_lo + sb * 16), qlo);
                _mm_store_si128((__m128i *)(out_b->qs_hi + sb * 16), qhi);
                __m128i h0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qlo), ones16_128);
                __m128i h1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qhi), ones16_128);
                __m128i ht = _mm_add_epi32(h0, h1);
                ht = _mm_hadd_epi32(ht, ht);
                ht = _mm_hadd_epi32(ht, ht);
                int32_t sum_q = _mm_cvtsi128_si32(ht);
                if (sb == 0) {
                    out_b->d0 = d;
                    out_b->bias0 = -8.0f * d * (float)sum_q;
                } else {
                    out_b->d1 = d;
                    out_b->bias1 = -8.0f * d * (float)sum_q;
                }
            }
            continue;
        }
#endif
        (void)use_avx2;
        for (int sb = 0; sb < 2; ++sb) {
            int sub_base = base + sb * 32;
            int sub_avail = cols - sub_base;
            if (sub_avail < 0) sub_avail = 0;
            if (sub_avail > 32) sub_avail = 32;
            float amax = 0.0f;
            for (int l = 0; l < sub_avail; ++l) {
                float av = fabsf(vec[sub_base + l]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            for (int l = 0; l < 16; ++l) {
                int q_lo = (l < sub_avail) ? (int)lrintf(vec[sub_base + l] * id) : 0;
                if (q_lo > 127) q_lo = 127; else if (q_lo < -127) q_lo = -127;
                out_b->qs_lo[sb * 16 + l] = (int8_t)q_lo;
                sum_q += q_lo;

                int q_hi = (l + 16 < sub_avail) ? (int)lrintf(vec[sub_base + l + 16] * id) : 0;
                if (q_hi > 127) q_hi = 127; else if (q_hi < -127) q_hi = -127;
                out_b->qs_hi[sb * 16 + l] = (int8_t)q_hi;
                sum_q += q_hi;
            }
            if (sb == 0) {
                out_b->d0 = d;
                out_b->bias0 = -8.0f * d * (float)sum_q;
            } else {
                out_b->d1 = d;
                out_b->bias1 = -8.0f * d * (float)sum_q;
            }
        }
    }
}

static inline void quantize_vec_q8_32x2(LilaQ8_32x2Block *dst, const float *vec, int cols) {
    quantize_vec_q8_32x2_strided(dst, 1, vec, cols);
}

static inline void lila_rmsnorm_quantize_q8_32x2(LilaQ8_32x2Block *dst, const float *x, const float *w, int cols, float eps) {
    float inv = lila_rmsnorm_inv_rms(x, cols, eps);
    int n_blk = (cols + Q4_0X2_GROUP_SIZE - 1) / Q4_0X2_GROUP_SIZE;
    int use_avx2 = 0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    use_avx2 = asi_cpu_has_avx2_fma_f16c();
#endif
    for (int b = 0; b < n_blk; ++b) {
        LilaQ8_32x2Block *out_b = &dst[b];
        int base = b * Q4_0X2_GROUP_SIZE;
        int avail = cols - base;
        if (avail > Q4_0X2_GROUP_SIZE) avail = Q4_0X2_GROUP_SIZE;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        if (use_avx2 && avail == Q4_0X2_GROUP_SIZE) {
            const __m256 vinv = _mm256_set1_ps(inv);
            const __m256 sign_mask = _mm256_set1_ps(-0.0f);
            const __m128i ones8 = _mm_set1_epi8(1);
            const __m128i ones16_128 = _mm_set1_epi16(1);
            for (int sb = 0; sb < 2; ++sb) {
                int off = base + sb * 32;
                __m256 n0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off +  0), vinv), _mm256_loadu_ps(w + off +  0));
                __m256 n1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off +  8), vinv), _mm256_loadu_ps(w + off +  8));
                __m256 n2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16), vinv), _mm256_loadu_ps(w + off + 16));
                __m256 n3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24), vinv), _mm256_loadu_ps(w + off + 24));
                __m256 vmax = _mm256_max_ps(
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, n0), _mm256_andnot_ps(sign_mask, n1)),
                    _mm256_max_ps(_mm256_andnot_ps(sign_mask, n2), _mm256_andnot_ps(sign_mask, n3)));
                __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                float amax = _mm_cvtss_f32(m128);
                float d = amax / 127.0f;
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                __m256 vid = _mm256_set1_ps(id);
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(n0, vid));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(n1, vid));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(n2, vid));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(n3, vid));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                __m128i qlo = _mm256_castsi256_si128(q8);
                __m128i qhi = _mm256_extracti128_si256(q8, 1);
                _mm_store_si128((__m128i *)(out_b->qs_lo + sb * 16), qlo);
                _mm_store_si128((__m128i *)(out_b->qs_hi + sb * 16), qhi);
                __m128i h0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qlo), ones16_128);
                __m128i h1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qhi), ones16_128);
                __m128i ht = _mm_add_epi32(h0, h1);
                ht = _mm_hadd_epi32(ht, ht);
                ht = _mm_hadd_epi32(ht, ht);
                int32_t sum_q = _mm_cvtsi128_si32(ht);
                if (sb == 0) {
                    out_b->d0 = d;
                    out_b->bias0 = -8.0f * d * (float)sum_q;
                } else {
                    out_b->d1 = d;
                    out_b->bias1 = -8.0f * d * (float)sum_q;
                }
            }
            continue;
        }
#endif
        (void)use_avx2;
        float nb[64];
        for (int l = 0; l < avail; ++l) nb[l] = x[base + l] * inv * w[base + l];
        for (int sb = 0; sb < 2; ++sb) {
            int sub_off = sb * 32;
            int sub_avail = avail - sub_off;
            if (sub_avail < 0) sub_avail = 0;
            if (sub_avail > 32) sub_avail = 32;
            float amax = 0.0f;
            for (int l = 0; l < sub_avail; ++l) {
                float av = fabsf(nb[sub_off + l]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            for (int l = 0; l < 16; ++l) {
                int q_lo = (l < sub_avail) ? (int)lrintf(nb[sub_off + l] * id) : 0;
                if (q_lo > 127) q_lo = 127; else if (q_lo < -127) q_lo = -127;
                out_b->qs_lo[sb * 16 + l] = (int8_t)q_lo;
                sum_q += q_lo;

                int q_hi = (l + 16 < sub_avail) ? (int)lrintf(nb[sub_off + l + 16] * id) : 0;
                if (q_hi > 127) q_hi = 127; else if (q_hi < -127) q_hi = -127;
                out_b->qs_hi[sb * 16 + l] = (int8_t)q_hi;
                sum_q += q_hi;
            }
            if (sb == 0) {
                out_b->d0 = d;
                out_b->bias0 = -8.0f * d * (float)sum_q;
            } else {
                out_b->d1 = d;
                out_b->bias1 = -8.0f * d * (float)sum_q;
            }
        }
    }
}

static inline float q4_0x2_dot_q8_32x2_scalar(const uint8_t *row_ptr, const LilaQ8_32x2Block *qx, int n_blk) {
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk = row_ptr + (size_t)b * Q4_0X2_BLOCK_SIZE;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk + 0, 2);
        memcpy(&d1_raw, blk + 2, 2);
        float sw0 = fp16_to_fp32(d0_raw);
        float sw1 = fp16_to_fp32(d1_raw);
        const uint8_t *qs0 = blk + 4;
        const uint8_t *qs1 = blk + 20;
        const LilaQ8_32x2Block *xb = &qx[b];
        int32_t sumi0 = 0, sumi1 = 0;
        for (int l = 0; l < 16; ++l) {
            uint8_t b0 = qs0[l];
            uint8_t b1 = qs1[l];
            sumi0 += (int32_t)(b0 & 0x0Fu) * (int32_t)xb->qs_lo[l]
                   + (int32_t)(b0 >> 4)    * (int32_t)xb->qs_hi[l];
            sumi1 += (int32_t)(b1 & 0x0Fu) * (int32_t)xb->qs_lo[l + 16]
                   + (int32_t)(b1 >> 4)    * (int32_t)xb->qs_hi[l + 16];
        }
        acc += (float)sumi0 * (sw0 * xb->d0) + sw0 * xb->bias0
             + (float)sumi1 * (sw1 * xb->d1) + sw1 * xb->bias1;
    }
    return acc;
}

static inline float q4_0x2_dot_q8_32x2_simd(const uint8_t *row_ptr, const LilaQ8_32x2Block *qx, int n_blk) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * Q4_0X2_BLOCK_SIZE;
            uint16_t d0_raw, d1_raw;
            memcpy(&d0_raw, blk + 0, 2);
            memcpy(&d1_raw, blk + 2, 2);
            float sw0 = _cvtsh_ss(d0_raw);
            float sw1 = _cvtsh_ss(d1_raw);
            const LilaQ8_32x2Block *xb = &qx[b];
            __m256i wb = _mm256_loadu_si256((const __m256i *)(blk + 4));
            __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
            __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
            __m256i p = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb, mask_lo), x_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo), x_hi), ones16));
            __m256 vscale = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_set1_ps(sw0 * xb->d0)),
                _mm_set1_ps(sw1 * xb->d1), 1);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), vscale, acc);
            bias += sw0 * xb->bias0 + sw1 * xb->bias1;
        }
        return lila_hsum_f32_avx2(acc) + bias;
    }
#endif
    return q4_0x2_dot_q8_32x2_scalar(row_ptr, qx, n_blk);
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
static inline void q4_0x2_dot2_q8_32x2_avx2(const uint8_t *r0, const uint8_t *r1,
                                            const LilaQ8_32x2Block *qx, int n_blk,
                                            float *out0, float *out1) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m128 vb01 = _mm_setzero_ps();
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk0 = r0 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        const uint8_t *blk1 = r1 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        if (b + 2 < n_blk) {
            LILA_PREFETCH(blk0 + 2 * Q4_0X2_BLOCK_SIZE);
            LILA_PREFETCH(blk1 + 2 * Q4_0X2_BLOCK_SIZE);
        }
        uint32_t h0, h1;
        memcpy(&h0, blk0, 4);
        memcpy(&h1, blk1, 4);
        uint64_t h01 = (uint64_t)h0 | ((uint64_t)h1 << 32);
        __m128 s01 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)h01));

        const LilaQ8_32x2Block *xb = &qx[b];
        __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
        __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
        __m256i wb0  = _mm256_loadu_si256((const __m256i *)(blk0 + 4));
        __m256i wb1  = _mm256_loadu_si256((const __m256i *)(blk1 + 4));

        __m256i p0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
        __m256i p1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));

        __m128 xd = _mm_set_ps(xb->d1, xb->d0, xb->d1, xb->d0);
        __m128 vbias = _mm_set_ps(xb->bias1, xb->bias0, xb->bias1, xb->bias0);
        __m128 fs01 = _mm_mul_ps(s01, xd);
        vb01 = _mm_fmadd_ps(s01, vbias, vb01);

        __m256 vs0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(0,0,0,0))),
                                          _mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(1,1,1,1)), 1);
        __m256 vs1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(2,2,2,2))),
                                          _mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(3,3,3,3)), 1);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), vs0, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), vs1, a1);
    }
    float b01_arr[4];
    _mm_storeu_ps(b01_arr, vb01);
    *out0 = lila_hsum_f32_avx2(a0) + (b01_arr[0] + b01_arr[1]);
    *out1 = lila_hsum_f32_avx2(a1) + (b01_arr[2] + b01_arr[3]);
}

static inline void q4_0x2_dot4_q8_32x2_avx2(const uint8_t *r0, const uint8_t *r1,
                                            const uint8_t *r2, const uint8_t *r3,
                                            const LilaQ8_32x2Block *qx, int n_blk,
                                            float *out0, float *out1,
                                            float *out2, float *out3) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m128 vb01 = _mm_setzero_ps();
    __m128 vb23 = _mm_setzero_ps();
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk0 = r0 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        const uint8_t *blk1 = r1 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        const uint8_t *blk2 = r2 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        const uint8_t *blk3 = r3 + (size_t)b * Q4_0X2_BLOCK_SIZE;
        if (b + 2 < n_blk) {
            LILA_PREFETCH(blk0 + 2 * Q4_0X2_BLOCK_SIZE);
            LILA_PREFETCH(blk1 + 2 * Q4_0X2_BLOCK_SIZE);
            LILA_PREFETCH(blk2 + 2 * Q4_0X2_BLOCK_SIZE);
            LILA_PREFETCH(blk3 + 2 * Q4_0X2_BLOCK_SIZE);
        }

        const LilaQ8_32x2Block *xb = &qx[b];
        __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
        __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
        __m128 xd = _mm_set_ps(xb->d1, xb->d0, xb->d1, xb->d0);
        __m128 vbias = _mm_set_ps(xb->bias1, xb->bias0, xb->bias1, xb->bias0);

        uint32_t h0, h1, h2, h3;
        memcpy(&h0, blk0, 4); memcpy(&h1, blk1, 4);
        memcpy(&h2, blk2, 4); memcpy(&h3, blk3, 4);
        __m128 s01 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h0 | ((uint64_t)h1 << 32))));
        __m128 s23 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h2 | ((uint64_t)h3 << 32))));
        __m128 fs01 = _mm_mul_ps(s01, xd);
        __m128 fs23 = _mm_mul_ps(s23, xd);
        vb01 = _mm_fmadd_ps(s01, vbias, vb01);
        vb23 = _mm_fmadd_ps(s23, vbias, vb23);

        __m256i wb0 = _mm256_loadu_si256((const __m256i *)(blk0 + 4));
        __m256i wb1 = _mm256_loadu_si256((const __m256i *)(blk1 + 4));
        __m256i wb2 = _mm256_loadu_si256((const __m256i *)(blk2 + 4));
        __m256i wb3 = _mm256_loadu_si256((const __m256i *)(blk3 + 4));

        __m256i p0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
        __m256i p1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));
        __m256i p2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb2, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb2, 4), mask_lo), x_hi), ones16));
        __m256i p3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb3, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb3, 4), mask_lo), x_hi), ones16));

        __m256 vs0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(0,0,0,0))),
                                          _mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(1,1,1,1)), 1);
        __m256 vs1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(2,2,2,2))),
                                          _mm_shuffle_ps(fs01, fs01, _MM_SHUFFLE(3,3,3,3)), 1);
        __m256 vs2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs23, fs23, _MM_SHUFFLE(0,0,0,0))),
                                          _mm_shuffle_ps(fs23, fs23, _MM_SHUFFLE(1,1,1,1)), 1);
        __m256 vs3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs23, fs23, _MM_SHUFFLE(2,2,2,2))),
                                          _mm_shuffle_ps(fs23, fs23, _MM_SHUFFLE(3,3,3,3)), 1);

        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), vs0, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), vs1, a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), vs2, a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), vs3, a3);
    }
    float b01_arr[4], b23_arr[4];
    _mm_storeu_ps(b01_arr, vb01);
    _mm_storeu_ps(b23_arr, vb23);
    *out0 = lila_hsum_f32_avx2(a0) + (b01_arr[0] + b01_arr[1]);
    *out1 = lila_hsum_f32_avx2(a1) + (b01_arr[2] + b01_arr[3]);
    *out2 = lila_hsum_f32_avx2(a2) + (b23_arr[0] + b23_arr[1]);
    *out3 = lila_hsum_f32_avx2(a3) + (b23_arr[2] + b23_arr[3]);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline void q4_0x2_dot8_q8_32x2_avx512(const uint8_t *r0, const uint8_t *r1,
                                              const uint8_t *r2, const uint8_t *r3,
                                              const uint8_t *r4, const uint8_t *r5,
                                              const uint8_t *r6, const uint8_t *r7,
                                              const LilaQ8_32x2Block *qx, int n_blk,
                                              float *out_base) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    __m128 vb01 = _mm_setzero_ps(), vb23 = _mm_setzero_ps();
    __m128 vb45 = _mm_setzero_ps(), vb67 = _mm_setzero_ps();
    for (int b = 0; b < n_blk; ++b) {
        size_t boff = (size_t)b * Q4_0X2_BLOCK_SIZE;
        const uint8_t *p[8] = { r0 + boff, r1 + boff, r2 + boff, r3 + boff,
                                r4 + boff, r5 + boff, r6 + boff, r7 + boff };
        if (b + 2 < n_blk) {
            for (int k = 0; k < 8; ++k) LILA_PREFETCH(p[k] + 2 * Q4_0X2_BLOCK_SIZE);
        }
        const LilaQ8_32x2Block *xb = &qx[b];
        __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
        __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
        __m128 xd = _mm_set_ps(xb->d1, xb->d0, xb->d1, xb->d0);
        __m128 vbias = _mm_set_ps(xb->bias1, xb->bias0, xb->bias1, xb->bias0);
        uint32_t h[8];
        for (int k = 0; k < 8; ++k) memcpy(&h[k], p[k], 4);
        __m128 s01 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h[0] | ((uint64_t)h[1] << 32))));
        __m128 s23 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h[2] | ((uint64_t)h[3] << 32))));
        __m128 s45 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h[4] | ((uint64_t)h[5] << 32))));
        __m128 s67 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)h[6] | ((uint64_t)h[7] << 32))));
        vb01 = _mm_fmadd_ps(s01, vbias, vb01);
        vb23 = _mm_fmadd_ps(s23, vbias, vb23);
        vb45 = _mm_fmadd_ps(s45, vbias, vb45);
        vb67 = _mm_fmadd_ps(s67, vbias, vb67);
        __m128 fs01 = _mm_mul_ps(s01, xd), fs23 = _mm_mul_ps(s23, xd);
        __m128 fs45 = _mm_mul_ps(s45, xd), fs67 = _mm_mul_ps(s67, xd);
        __m256 *accs[8] = { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7 };
        __m128 fss[4] = { fs01, fs23, fs45, fs67 };
        for (int k = 0; k < 8; ++k) {
            __m256i wb = _mm256_loadu_si256((const __m256i *)(p[k] + 4));
            __m256i pk = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb, mask_lo), x_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo), x_hi), ones16));
            __m128 fs = fss[k >> 1];
            __m256 vs = (k & 1)
                ? _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs, fs, _MM_SHUFFLE(2,2,2,2))),
                                       _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(3,3,3,3)), 1)
                : _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(fs, fs, _MM_SHUFFLE(0,0,0,0))),
                                       _mm_shuffle_ps(fs, fs, _MM_SHUFFLE(1,1,1,1)), 1);
            *accs[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pk), vs, *accs[k]);
        }
    }
    float b_arr[16];
    _mm_storeu_ps(b_arr + 0, vb01);
    _mm_storeu_ps(b_arr + 4, vb23);
    _mm_storeu_ps(b_arr + 8, vb45);
    _mm_storeu_ps(b_arr + 12, vb67);
    __m256 accs[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
    for (int k = 0; k < 8; ++k) {
        out_base[k] = lila_hsum_f32_avx2(accs[k]) + (b_arr[2 * k] + b_arr[2 * k + 1]);
    }
}
#endif

static inline void q4_0x2_dot_1xB_q8_avx2(const uint8_t *row_ptr,
                                          const LilaQ8_32x2Block *qx_all,
                                          int qx_stride,
                                          int t0,
                                          int k_cnt,
                                          int n_blk,
                                          float * const out_ptrs[3],
                                          int row_idx) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t *blk = row_ptr + (size_t)b * Q4_0X2_BLOCK_SIZE;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk + 0, 2); memcpy(&d1_raw, blk + 2, 2);
        float sw0 = _cvtsh_ss(d0_raw), sw1 = _cvtsh_ss(d1_raw);
        __m256i wb = _mm256_loadu_si256((const __m256i *)(blk + 4));
        __m256i w_lo = _mm256_and_si256(wb, mask_lo);
        __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);
        const LilaQ8_32x2Block *xb = qx_all + (size_t)b * (size_t)qx_stride + (size_t)t0;

        {
            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)xb[0].qs_lo)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)xb[0].qs_hi)), ones16));
            __m256 vs0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(sw0 * xb[0].d0)), _mm_set1_ps(sw1 * xb[0].d1), 1);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), vs0, a0);
            b0 += sw0 * xb[0].bias0 + sw1 * xb[0].bias1;
        }
        if (k_cnt >= 2) {
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)xb[1].qs_lo)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)xb[1].qs_hi)), ones16));
            __m256 vs1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(sw0 * xb[1].d0)), _mm_set1_ps(sw1 * xb[1].d1), 1);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), vs1, a1);
            b1 += sw0 * xb[1].bias0 + sw1 * xb[1].bias1;
        }
        if (k_cnt >= 3) {
            __m256i p2 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)xb[2].qs_lo)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)xb[2].qs_hi)), ones16));
            __m256 vs2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(sw0 * xb[2].d0)), _mm_set1_ps(sw1 * xb[2].d1), 1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), vs2, a2);
            b2 += sw0 * xb[2].bias0 + sw1 * xb[2].bias1;
        }
    }
    if (out_ptrs[0]) out_ptrs[0][row_idx] = lila_hsum_f32_avx2(a0) + b0;
    if (k_cnt >= 2 && out_ptrs[1]) out_ptrs[1][row_idx] = lila_hsum_f32_avx2(a1) + b1;
    if (k_cnt >= 3 && out_ptrs[2]) out_ptrs[2][row_idx] = lila_hsum_f32_avx2(a2) + b2;
}
#endif

static inline void q4_0x2_matvec_range(float *out, const uint8_t *w, const LilaQ8_32x2Block *qx,
                                       int start, int end, int n_blk) {
    size_t rb = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
    int i = start;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        for (; i + 7 < end; i += 8) {
            const uint8_t *rp = w + (size_t)i * rb;
            q4_0x2_dot8_q8_32x2_avx512(rp, rp + rb, rp + 2 * rb, rp + 3 * rb,
                                       rp + 4 * rb, rp + 5 * rb, rp + 6 * rb, rp + 7 * rb,
                                       qx, n_blk, &out[i]);
        }
    }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        for (; i + 3 < end; i += 4) {
            const uint8_t *rp = w + (size_t)i * rb;
            q4_0x2_dot4_q8_32x2_avx2(rp, rp + rb, rp + 2 * rb, rp + 3 * rb,
                                     qx, n_blk, &out[i], &out[i + 1], &out[i + 2], &out[i + 3]);
        }
        for (; i + 1 < end; i += 2) {
            const uint8_t *rp = w + (size_t)i * rb;
            q4_0x2_dot2_q8_32x2_avx2(rp, rp + rb, qx, n_blk, &out[i], &out[i + 1]);
        }
    }
#endif
    for (; i < end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        out[i] = q4_0x2_dot_q8_32x2_simd(rp, qx, n_blk);
    }
}

static inline void q4_0x2_matmul_batch_q8_range(float *out, const uint8_t *w,
                                                const LilaQ8_32x2Block *qx_all,
                                                int n_tokens, int row_start, int row_end,
                                                int total_rows, int n_blk) {
    size_t rb = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        for (int t0 = 0; t0 < n_tokens; ) {
            int rem = n_tokens - t0;
            int k_cnt = (rem == 4) ? 2 : ((rem >= ASI_SPEC_MAX_BATCH_16YMM) ? ASI_SPEC_MAX_BATCH_16YMM : rem);
            float *out_ptrs[3] = {
                out + (size_t)(t0 + 0) * (size_t)total_rows,
                (k_cnt >= 2) ? (out + (size_t)(t0 + 1) * (size_t)total_rows) : NULL,
                (k_cnt >= 3) ? (out + (size_t)(t0 + 2) * (size_t)total_rows) : NULL
            };
            for (int i = row_start; i < row_end; ++i) {
                const uint8_t *rp = w + (size_t)i * rb;
                if (i + 2 < row_end) lila_prefetch_row(rp + 2 * rb, rb);
                q4_0x2_dot_1xB_q8_avx2(rp, qx_all, n_tokens, t0, k_cnt, n_blk, out_ptrs, i);
            }
            t0 += k_cnt;
        }
        return;
    }
#endif
    for (int i = row_start; i < row_end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 2 < row_end) lila_prefetch_row(rp + 2 * rb, rb);
        for (int t = 0; t < n_tokens; ++t) {
            float acc = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                acc += q4_0x2_dot_q8_32x2_simd(rp + (size_t)b * Q4_0X2_BLOCK_SIZE,
                                                qx_all + (size_t)b * (size_t)n_tokens + (size_t)t, 1);
            }
            out[(size_t)t * (size_t)total_rows + (size_t)i] = acc;
        }
    }
}

static inline void q4_0x2_matmul_batch_q8_split_range(float *out0, float *out_rest,
                                                      const uint8_t *w,
                                                      const LilaQ8_32x2Block *qx_all,
                                                      int n_tokens, int row_start, int row_end,
                                                      int total_rows, int n_blk) {
    size_t rb = (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
    float *all_ptrs[4] = {
        out0,
        (n_tokens > 1 && out_rest) ? (out_rest + (size_t)0 * (size_t)total_rows) : NULL,
        (n_tokens > 2 && out_rest) ? (out_rest + (size_t)1 * (size_t)total_rows) : NULL,
        (n_tokens > 3 && out_rest) ? (out_rest + (size_t)2 * (size_t)total_rows) : NULL
    };
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c() && n_tokens >= 1 && n_tokens <= 4) {
        for (int t0 = 0; t0 < n_tokens; ) {
            int rem = n_tokens - t0;
            int k_cnt = (rem == 4) ? 2 : ((rem >= ASI_SPEC_MAX_BATCH_16YMM) ? ASI_SPEC_MAX_BATCH_16YMM : rem);
            float *ptrs[3] = {
                all_ptrs[t0 + 0],
                (k_cnt >= 2) ? all_ptrs[t0 + 1] : NULL,
                (k_cnt >= 3) ? all_ptrs[t0 + 2] : NULL
            };
            for (int i = row_start; i < row_end; ++i) {
                const uint8_t *rp = w + (size_t)i * rb;
                if (i + 2 < row_end) lila_prefetch_row(rp + 2 * rb, rb);
                q4_0x2_dot_1xB_q8_avx2(rp, qx_all, n_tokens, t0, k_cnt, n_blk, ptrs, i);
            }
            t0 += k_cnt;
        }
        return;
    }
#endif
    for (int i = row_start; i < row_end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        for (int t = 0; t < n_tokens && t < 4; ++t) {
            float acc = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                acc += q4_0x2_dot_q8_32x2_simd(rp + (size_t)b * Q4_0X2_BLOCK_SIZE,
                                                qx_all + (size_t)b * (size_t)n_tokens + (size_t)t, 1);
            }
            if (all_ptrs[t]) all_ptrs[t][i] = acc;
        }
    }
}

static inline size_t lila_quant_block_bytes(uint32_t quant_type, int is_repacked) {
    if (quant_type == 12) return Q4_K_BLOCK_SIZE;
    if (quant_type == 102u) return Q4_0X2_BLOCK_SIZE;
    if (quant_type == 14) return is_repacked ? sizeof(LilaQ6KRepackedBlock) : Q6_K_BLOCK_SIZE;
    return 0;
}


#ifndef Q4_0_GROUP_SIZE
#define Q4_0_GROUP_SIZE 32
#define Q4_0_BLOCK_SIZE 18
#endif

static inline float q4_0_dot_fp32(const uint8_t *row_ptr, const float *x, int cols) {
    int nb = (cols + 31) / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = row_ptr + (size_t)b * Q4_0_BLOCK_SIZE;
        uint16_t d_raw;
        memcpy(&d_raw, blk, 2);
        float d = fp16_to_fp32(d_raw);
        const uint8_t *qs = blk + 2;
        int base = b * 32;
        int rem = cols - base;
        float sum = 0.0f;
        if (rem >= 32) {
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qs[j];
                sum += (float)((int)(byte & 0x0Fu) - 8) * x[base + j];
                sum += (float)((int)(byte >> 4) - 8) * x[base + 16 + j];
            }
        } else {
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qs[j];
                if (j < rem)      sum += (float)((int)(byte & 0x0Fu) - 8) * x[base + j];
                if (16 + j < rem) sum += (float)((int)(byte >> 4) - 8) * x[base + 16 + j];
            }
        }
        total += d * sum;
    }
    return total;
}

static inline float q4_0_dot_q8_32x2_scalar(const uint8_t *row_ptr, const LilaQ8_32x2Block *qx, int cols) {
    int n_blk32 = (cols + 31) / 32;
    int pairs = n_blk32 / 2;
    float acc = 0.0f;
    for (int b = 0; b < pairs; ++b) {
        const uint8_t *blk0 = row_ptr + (size_t)(2 * b) * Q4_0_BLOCK_SIZE;
        const uint8_t *blk1 = blk0 + Q4_0_BLOCK_SIZE;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk0, 2);
        memcpy(&d1_raw, blk1, 2);
        float sw0 = fp16_to_fp32(d0_raw);
        float sw1 = fp16_to_fp32(d1_raw);
        const LilaQ8_32x2Block *xb = &qx[b];
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte0 = blk0[2 + j];
            uint8_t byte1 = blk1[2 + j];
            s0 += (int32_t)(byte0 & 0x0Fu) * (int32_t)xb->qs_lo[j]
                + (int32_t)(byte0 >> 4)   * (int32_t)xb->qs_hi[j];
            s1 += (int32_t)(byte1 & 0x0Fu) * (int32_t)xb->qs_lo[16 + j]
                + (int32_t)(byte1 >> 4)   * (int32_t)xb->qs_hi[16 + j];
        }
        acc += sw0 * (xb->d0 * (float)s0 + xb->bias0)
             + sw1 * (xb->d1 * (float)s1 + xb->bias1);
    }
    if (n_blk32 & 1) {
        const uint8_t *blk0 = row_ptr + (size_t)(2 * pairs) * Q4_0_BLOCK_SIZE;
        uint16_t d0_raw;
        memcpy(&d0_raw, blk0, 2);
        float sw0 = fp16_to_fp32(d0_raw);
        const LilaQ8_32x2Block *xb = &qx[pairs];
        int32_t s0 = 0;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte0 = blk0[2 + j];
            s0 += (int32_t)(byte0 & 0x0Fu) * (int32_t)xb->qs_lo[j]
                + (int32_t)(byte0 >> 4)   * (int32_t)xb->qs_hi[j];
        }
        acc += sw0 * (xb->d0 * (float)s0 + xb->bias0);
    }
    return acc;
}

static inline float q4_0_dot_q8_32x2_simd(const uint8_t *row_ptr, const LilaQ8_32x2Block *qx, int cols) {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        int n_blk32 = (cols + 31) / 32;
        int pairs = n_blk32 / 2;
        const __m256i mask_lo = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < pairs; ++b) {
            const uint8_t *blk0 = row_ptr + (size_t)(2 * b) * Q4_0_BLOCK_SIZE;
            const uint8_t *blk1 = blk0 + Q4_0_BLOCK_SIZE;
            uint16_t d0_raw, d1_raw;
            memcpy(&d0_raw, blk0, 2);
            memcpy(&d1_raw, blk1, 2);
            float sw0 = _cvtsh_ss(d0_raw);
            float sw1 = _cvtsh_ss(d1_raw);
            const LilaQ8_32x2Block *xb = &qx[b];
            __m256i wb = _mm256_set_m128i(
                _mm_loadu_si128((const __m128i *)(blk1 + 2)),
                _mm_loadu_si128((const __m128i *)(blk0 + 2)));
            __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
            __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
            __m256i p = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb, mask_lo), x_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo), x_hi), ones16));
            __m256 vscale = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_set1_ps(sw0 * xb->d0)),
                _mm_set1_ps(sw1 * xb->d1), 1);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), vscale, acc);
            bias += sw0 * xb->bias0 + sw1 * xb->bias1;
        }
        float res = lila_hsum_f32_avx2(acc) + bias;
        if (n_blk32 & 1) {
            const uint8_t *blk0 = row_ptr + (size_t)(2 * pairs) * Q4_0_BLOCK_SIZE;
            uint16_t d0_raw;
            memcpy(&d0_raw, blk0, 2);
            float sw0 = _cvtsh_ss(d0_raw);
            const LilaQ8_32x2Block *xb = &qx[pairs];
            int32_t s0 = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte0 = blk0[2 + j];
                s0 += (int32_t)(byte0 & 0x0Fu) * (int32_t)xb->qs_lo[j]
                    + (int32_t)(byte0 >> 4)   * (int32_t)xb->qs_hi[j];
            }
            res += sw0 * (xb->d0 * (float)s0 + xb->bias0);
        }
        return res;
    }
#endif
    return q4_0_dot_q8_32x2_scalar(row_ptr, qx, cols);
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
static inline void q4_0_dot2_q8_32x2_avx2(const uint8_t *r0, const uint8_t *r1,
                                          const LilaQ8_32x2Block *qx, int cols,
                                          float *out0, float *out1) {
    int n_blk32 = (cols + 31) / 32;
    int pairs = n_blk32 / 2;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;
    for (int b = 0; b < pairs; ++b) {
        const uint8_t *blk0_0 = r0 + (size_t)(2 * b) * Q4_0_BLOCK_SIZE;
        const uint8_t *blk0_1 = blk0_0 + Q4_0_BLOCK_SIZE;
        const uint8_t *blk1_0 = r1 + (size_t)(2 * b) * Q4_0_BLOCK_SIZE;
        const uint8_t *blk1_1 = blk1_0 + Q4_0_BLOCK_SIZE;
        uint16_t d00_raw, d01_raw, d10_raw, d11_raw;
        memcpy(&d00_raw, blk0_0, 2); memcpy(&d01_raw, blk0_1, 2);
        memcpy(&d10_raw, blk1_0, 2); memcpy(&d11_raw, blk1_1, 2);
        float sw0_0 = _cvtsh_ss(d00_raw), sw0_1 = _cvtsh_ss(d01_raw);
        float sw1_0 = _cvtsh_ss(d10_raw), sw1_1 = _cvtsh_ss(d11_raw);
        const LilaQ8_32x2Block *xb = &qx[b];
        __m256i x_lo = _mm256_load_si256((const __m256i *)xb->qs_lo);
        __m256i x_hi = _mm256_load_si256((const __m256i *)xb->qs_hi);
        __m256i wb0 = _mm256_set_m128i(
            _mm_loadu_si128((const __m128i *)(blk0_1 + 2)),
            _mm_loadu_si128((const __m128i *)(blk0_0 + 2)));
        __m256i wb1 = _mm256_set_m128i(
            _mm_loadu_si128((const __m128i *)(blk1_1 + 2)),
            _mm_loadu_si128((const __m128i *)(blk1_0 + 2)));

        __m256i p0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
        __m256i p1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));

        __m256 vs0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(sw0_0 * xb->d0)), _mm_set1_ps(sw0_1 * xb->d1), 1);
        __m256 vs1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(sw1_0 * xb->d0)), _mm_set1_ps(sw1_1 * xb->d1), 1);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), vs0, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), vs1, a1);
        b0 += sw0_0 * xb->bias0 + sw0_1 * xb->bias1;
        b1 += sw1_0 * xb->bias0 + sw1_1 * xb->bias1;
    }
    float res0 = lila_hsum_f32_avx2(a0) + b0;
    float res1 = lila_hsum_f32_avx2(a1) + b1;
    if (n_blk32 & 1) {
        const uint8_t *blk0 = r0 + (size_t)(2 * pairs) * Q4_0_BLOCK_SIZE;
        const uint8_t *blk1 = r1 + (size_t)(2 * pairs) * Q4_0_BLOCK_SIZE;
        uint16_t d0_raw, d1_raw;
        memcpy(&d0_raw, blk0, 2); memcpy(&d1_raw, blk1, 2);
        float sw0 = _cvtsh_ss(d0_raw), sw1 = _cvtsh_ss(d1_raw);
        const LilaQ8_32x2Block *xb = &qx[pairs];
        int32_t s0 = 0, s1 = 0;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte0 = blk0[2 + j], byte1 = blk1[2 + j];
            s0 += (int32_t)(byte0 & 0x0Fu) * (int32_t)xb->qs_lo[j]
                + (int32_t)(byte0 >> 4)   * (int32_t)xb->qs_hi[j];
            s1 += (int32_t)(byte1 & 0x0Fu) * (int32_t)xb->qs_lo[j]
                + (int32_t)(byte1 >> 4)   * (int32_t)xb->qs_hi[j];
        }
        res0 += sw0 * (xb->d0 * (float)s0 + xb->bias0);
        res1 += sw1 * (xb->d0 * (float)s1 + xb->bias0);
    }
    *out0 = res0;
    *out1 = res1;
}
#endif

static inline void q4_0_matvec_range(float *out, const uint8_t *w, const LilaQ8_32x2Block *qx,
                                     int start, int end, int cols) {
    size_t rb = (size_t)((cols + 31) / 32) * Q4_0_BLOCK_SIZE;
    int i = start;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (asi_cpu_has_avx2_fma_f16c()) {
        for (; i + 1 < end; i += 2) {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 3 < end) {
                lila_prefetch_row(rp + 2 * rb, rb);
                lila_prefetch_row(rp + 3 * rb, rb);
            }
            q4_0_dot2_q8_32x2_avx2(rp, rp + rb, qx, cols, &out[i], &out[i + 1]);
        }
    }
#endif
    for (; i < end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 2 < end) lila_prefetch_row(rp + 2 * rb, rb);
        out[i] = q4_0_dot_q8_32x2_simd(rp, qx, cols);
    }
}

static inline size_t lila_quant_row_bytes(int cols, uint32_t qt, int is_repacked) {
    (void)is_repacked;
    if (qt == 0u)   return (size_t)cols * 4u;
    if (qt == 1u)   return (size_t)cols * 2u;
    if (qt == 2u)   return ((size_t)(cols + 31) / 32u) * 18u;
    if (qt == 8u)   return ((size_t)(cols + 31) / 32u) * 34u;
    if (qt == 102u) return ((size_t)(cols + 63) / 64u) * Q4_0X2_BLOCK_SIZE;
    if (qt == 100u) return ((size_t)(cols + 63) / 64u) * Q4_REPACK_BLOCK_SIZE;
    if (qt == 12u)  return ((size_t)(cols + QK_K - 1) / QK_K) * Q4_K_BLOCK_SIZE;
    if (qt == 14u)  return ((size_t)(cols + QK_K - 1) / QK_K) * (is_repacked ? sizeof(LilaQ6KRepackedBlock) : Q6_K_BLOCK_SIZE);
    return 0;
}

static inline void lila_dequant_tensor_block(float *tmp, const uint8_t *block,
                                             uint32_t quant_type, int is_repacked) {
    if (quant_type == 102u) { dequant_q4_0x2_block(tmp, block); return; }
    if (quant_type == 12) {
        dequant_q4k_block(tmp, block);
    } else if (quant_type == 14) {
        if (is_repacked) dequant_q6k_repacked_block(tmp, (const LilaQ6KRepackedBlock *)block);
        else dequant_q6k_block(tmp, block);
    }
}


static inline void lila_dequant_row(float *out, const uint8_t *row_ptr, int cols, uint32_t qt, int is_repacked) {
    if (qt == 0u) {
        memcpy(out, row_ptr, (size_t)cols * sizeof(float));
        return;
    }
    if (qt == 1u) {
        for (int i = 0; i < cols; ++i) {
            uint16_t h;
            memcpy(&h, row_ptr + (size_t)i * 2u, 2u);
            out[i] = fp16_to_fp32(h);
        }
        return;
    }
    if (qt == 2u) {
        int nb = (cols + 31) / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 18u;
            uint16_t dr;
            memcpy(&dr, blk, 2u);
            float d = fp16_to_fp32(dr);
            const uint8_t *qs = blk + 2;
            int base = b * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qs[j];
                if (base + j < cols)      out[base + j]      = (float)((int)(byte & 0x0Fu) - 8) * d;
                if (base + 16 + j < cols) out[base + 16 + j] = (float)((int)(byte >> 4) - 8) * d;
            }
        }
        return;
    }
    if (qt == 8u) {
        int nb = (cols + 31) / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row_ptr + (size_t)b * 34u;
            uint16_t dr;
            memcpy(&dr, blk, 2u);
            float d = fp16_to_fp32(dr);
            const int8_t *qs = (const int8_t *)(blk + 2);
            int base = b * 32;
            for (int j = 0; j < 32 && base + j < cols; ++j) {
                out[base + j] = (float)qs[j] * d;
            }
        }
        return;
    }
    if (qt == 102u) { dequant_q4_0x2_row(out, row_ptr, cols); return; }
    if (qt == 14u && is_repacked) { dequant_q6k_repacked_row(out, row_ptr, cols); return; }
    if (qt == 14u) { dequant_q6k_row(out, row_ptr, cols); return; }
    size_t rb = lila_quant_block_bytes(qt, is_repacked);
    if (!rb) return;
    int nb = (cols + QK_K - 1) / QK_K;
    for (int b = 0; b < nb; ++b) {
        float tmp[QK_K];
        lila_dequant_tensor_block(tmp, row_ptr + (size_t)b * rb, qt, is_repacked);
        int rem = cols - b * QK_K;
        int n = rem < QK_K ? rem : QK_K;
        memcpy(out + b * QK_K, tmp, (size_t)n * sizeof(float));
    }
}

static inline float lila_quant_dot_fp32(const uint8_t *row_blocks, const float *x, int cols,
                                        uint32_t quant_type, int is_repacked) {
    size_t blk_bytes = lila_quant_block_bytes(quant_type, is_repacked);
    if (blk_bytes == 0) return 0.0f;
    float tmp[QK_K];
    float total = 0.0f;
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
    for (int b = 0; b < blocks_per_row; b++) {
        lila_dequant_tensor_block(tmp, row_blocks + (size_t)b * blk_bytes, quant_type, is_repacked);
        int base = b * QK_K;
        int n = cols - base;
        if (n > QK_K) n = QK_K;
        total += lila_fp32_dot_slice(tmp, x + base, n);
    }
    return total;
}

static inline void lila_quant_matmul_batch_fp32_range(
    const uint8_t *weight_data, const float *x_all, int x_stride,
    float *out, int n_tokens, int total_rows, int row_start, int row_end,
    int cols, uint32_t quant_type, int is_repacked)
{
    size_t blk_bytes = lila_quant_block_bytes(quant_type, is_repacked);
    if (blk_bytes == 0) return;
    int blocks_per_row = (cols + QK_K - 1) / QK_K;
    size_t row_bytes = (size_t)blocks_per_row * blk_bytes;
    float tmp[QK_K];
    float acc[64];

    for (int t_chunk = 0; t_chunk < n_tokens; t_chunk += 64) {
        int nt = n_tokens - t_chunk;
        if (nt > 64) nt = 64;
        for (int i = row_start; i < row_end; i++) {
            const uint8_t *row_ptr = weight_data + (size_t)i * row_bytes;
            for (int t = 0; t < nt; t++) acc[t] = 0.0f;
            for (int b = 0; b < blocks_per_row; b++) {
                lila_dequant_tensor_block(tmp, row_ptr + (size_t)b * blk_bytes, quant_type, is_repacked);
                int base = b * QK_K;
                int n = cols - base;
                if (n > QK_K) n = QK_K;
                for (int t = 0; t < nt; t++) {
                    const float *xt = x_all + (size_t)(t_chunk + t) * x_stride + base;
                    acc[t] += lila_fp32_dot_slice(tmp, xt, n);
                }
            }
            for (int t = 0; t < nt; t++) {
                out[(size_t)(t_chunk + t) * total_rows + i] = acc[t];
            }
        }
    }
}

#endif /* LILA_Q4K_H */


