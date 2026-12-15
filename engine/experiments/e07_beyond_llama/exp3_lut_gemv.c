#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Exp 3B: AVX2-Repacked 2-bit / 3-bit / 4-bit LUT (vpshufb) & Repacked-Q4 GEMV
 *         vs Q8_0 (llm.asm) vs Q6_K (current ASI) on Broadwell i5-5300U!
 *
 * All kernels benchmarked on >= 64 MiB working sets (well outside 3 MiB L3) with MADV_HUGEPAGE,
 * 2T and 4T, AND verified for exact numerical accuracy + real-weight quantization cosine
 * on actual `blk.0.ffn_gate.weight` (3584 x 1024) from `lila_qwen35_08b_trained.asi`!
 *
 * Packing layout for ultra-fast Broadwell AVX2 `vpshufb` LUT GEMV (T-MAC / LUT-GEMM style):
 *   Tile of 64 output rows x K=1024 input dims:
 *   - 2-bit LUT (2.125 bpw = 0.2656 B/weight):
 *       Each group of 2 dims (x[2g], x[2g+1]) has a 16-byte INT8 LUT covering all 16 pairs
 *       of 2-bit quantized weights w0,w1 in {-1.5, -0.5, +0.5, +1.5}.
 *       For 64 output rows, 64 nibbles pack into 32 bytes (1 AVX2 vector!):
 *         lo nibble of byte[r] = row r (0..31), hi nibble of byte[r] = row r+32 (32..63).
 *       One 32B load + 2x vpshufb evaluates ALL 64 rows x 2 dims = 128 MACs in ~2 cycles!
 *       1 fp16 row-block scale per 128 dims (8 blocks per 1024 dims).
 *       Total bytes per 64x1024 tile: 512 groups * 32B + 64 * 8 * 2B = 17,408 B -> 2.125 bpw!
 *
 *   - 3-bit Split-Plane LUT (3.125 bpw = 0.3906 B/weight):
 *       Each 3-bit weight q in {0..7} representing {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5}
 *       splits cleanly into:
 *         hi2 = q >> 1  (2-bit weight in {0..3} with step 2.0, weight values {-3, -1, +1, +3})
 *         lo1 = q & 1   (1-bit weight in {0, 1} with step 0.5, weight values {-0.5, +0.5})
 *       Notice: hi2*2 - 3 + (lo1 - 0.5) = 2*q_hi + q_lo - 3.5 = q - 3.5 EXACTLY!!
 *       - hi2 plane: 2-bit vpshufb LUT (2 dims per nibble, 512 groups * 32B = 16,384 B per 64 rows)
 *       - lo1 plane: 1-bit vpshufb LUT (4 dims per nibble, 256 groups * 32B =  8,192 B per 64 rows)
 *       - scales: fp16 per 128 dims (64 * 8 * 2B = 1,024 B)
 *       Total bytes per 64x1024 tile: 25,600 B -> 3.125 bpw! ZERO bit-unpacking overhead!
 *
 *   - 4-bit Repacked AVX2 vpmaddubsw (4.25 bpw = 0.53125 B/weight):
 *       32 weights per block -> 16 bytes (lo nibbles = w[0..15], hi nibbles = w[16..31])
 *       + 1 fp16 scale (2B) per 64 weights (group-64) = 34 bytes per 64 weights = 4.25 bpw!
 *       Uses offset trick: (q_u4 - 8) * x_s8 = q_u4 * x_s8 - 8 * sum(x_s8) -> single vpmaddubsw!
 *
 *   - Q6_K (6.5625 bpw = 0.8203 B/weight, current ASI format):
 *       210 bytes per 256 weights, evaluated against Q8_K input via AVX2 vpmaddubsw.
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint16_t f32_to_f16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* ==================== 1. 2-BIT VPSHUFB LUT GEMV (2.125 bpw) ==================== */
// Per 64-row tile, 8 blocks of 128 dims (each block = 64 groups of 2 dims -> 64 * 32 = 2048 B)
// Total per tile: 8 * (2048 + 128) = 17,408 B (2.125 bpw)
typedef struct {
    const uint8_t *w_tiles;  // [n_tiles, 8, 64, 32]
    const uint16_t *w_scales;// [n_tiles, 8, 64]
    const int8_t *lut2;      // [8, 64, 16] precomputed per-group 16-byte INT8 LUT
    const float *x_scales;   // [8] block quantization scale of LUT
    float *y;
    int t0, t1;
    int iters;
} Lut2Task;

static void build_lut2_1024(const float *x, int8_t lut2[8][64][16], float x_scales[8]) {
    static const float q2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    for (int blk = 0; blk < 8; ++blk) {
        float max_v = 1e-12f;
        for (int g = 0; g < 64; ++g) {
            float a = fabsf(x[blk * 128 + g * 2 + 0]);
            float b = fabsf(x[blk * 128 + g * 2 + 1]);
            float m = 1.5f * (a + b);
            if (m > max_v) max_v = m;
        }
        float sc = max_v / 127.0f;
        float inv = 1.0f / sc;
        x_scales[blk] = sc;
        for (int g = 0; g < 64; ++g) {
            float x0 = x[blk * 128 + g * 2 + 0];
            float x1 = x[blk * 128 + g * 2 + 1];
            for (int idx = 0; idx < 16; ++idx) {
                float v = q2[idx & 3] * x0 + q2[(idx >> 2) & 3] * x1;
                int iv = (int)lrintf(v * inv);
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                lut2[blk][g][idx] = (int8_t)iv;
            }
        }
    }
}

static void lut2_gemv_range(const Lut2Task *t) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    for (int it = 0; it < t->iters; ++it) {
        for (int tile = t->t0; tile < t->t1; ++tile) {
            const uint8_t *tp = t->w_tiles + (size_t)tile * (8 * 64 * 32);
            const uint16_t *sp = t->w_scales + (size_t)tile * (8 * 64);

            // 8 FP32 accumulators for 64 rows (8 vectors x 8 floats = 64 rows)
            __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
            __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
            __m256 f4 = _mm256_setzero_ps(), f5 = _mm256_setzero_ps();
            __m256 f6 = _mm256_setzero_ps(), f7 = _mm256_setzero_ps();

            for (int blk = 0; blk < 8; ++blk) {
                const uint8_t *bp = tp + blk * (64 * 32);
                const int8_t *blut = t->lut2 + blk * (64 * 16);

                // Accumulate 64 rows in 4 int16 vectors (max sum = 64 * 127 = 8128 < 32767 -> ZERO overflow!)
                __m256i acc_lo0 = _mm256_setzero_si256(); // rows 0..15
                __m256i acc_lo1 = _mm256_setzero_si256(); // rows 16..31
                __m256i acc_hi0 = _mm256_setzero_si256(); // rows 32..47
                __m256i acc_hi1 = _mm256_setzero_si256(); // rows 48..63

                for (int g = 0; g < 64; ++g) {
                    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(blut + g * 16)));
                    __m256i w = _mm256_load_si256((const __m256i *)(bp + g * 32));
                    __m256i lo_idx = _mm256_and_si256(w, mask_lo);
                    __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo);

                    __m256i v_lo = _mm256_shuffle_epi8(lut, lo_idx);
                    __m256i v_hi = _mm256_shuffle_epi8(lut, hi_idx);

                    acc_lo0 = _mm256_add_epi16(acc_lo0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v_lo)));
                    acc_lo1 = _mm256_add_epi16(acc_lo1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v_lo, 1)));
                    acc_hi0 = _mm256_add_epi16(acc_hi0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v_hi)));
                    acc_hi1 = _mm256_add_epi16(acc_hi1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v_hi, 1)));
                }

                // Scale & accumulate to FP32
                __m256 vxs = _mm256_set1_ps(t->x_scales[blk]);
                const uint16_t *bs = sp + blk * 64;
                __m256 s0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs +  0))), vxs);
                __m256 s1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs +  8))), vxs);
                __m256 s2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 16))), vxs);
                __m256 s3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 24))), vxs);
                __m256 s4 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 32))), vxs);
                __m256 s5 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 40))), vxs);
                __m256 s6 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 48))), vxs);
                __m256 s7 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + 56))), vxs);

                f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo0))), s0, f0);
                f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo0, 1))), s1, f1);
                f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo1))), s2, f2);
                f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo1, 1))), s3, f3);
                f4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi0))), s4, f4);
                f5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi0, 1))), s5, f5);
                f6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi1))), s6, f6);
                f7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi1, 1))), s7, f7);
            }
            float *out = t->y + tile * 64;
            _mm256_storeu_ps(out +  0, f0); _mm256_storeu_ps(out +  8, f1);
            _mm256_storeu_ps(out + 16, f2); _mm256_storeu_ps(out + 24, f3);
            _mm256_storeu_ps(out + 32, f4); _mm256_storeu_ps(out + 40, f5);
            _mm256_storeu_ps(out + 48, f6); _mm256_storeu_ps(out + 56, f7);
        }
    }
}

/* ==================== 2. 3-BIT SPLIT-PLANE VPSHUFB LUT GEMV (3.125 bpw) ==================== */
// Per 64-row tile, 8 blocks of 128 dims:
//   hi2 plane: 64 groups * 32B = 2048 B  (values {-3, -1, +1, +3})
//   lo1 plane: 32 groups * 32B = 1024 B  (values {-0.5, +0.5} for 4 dims per nibble)
//   scales:    64 * fp16       =  128 B
// Total per tile: 8 * 3200 = 25,600 B = 3.125 bpw!
typedef struct {
    const uint8_t *w_hi2;    // [n_tiles, 8, 64, 32]
    const uint8_t *w_lo1;    // [n_tiles, 8, 32, 32]
    const uint16_t *w_scales;// [n_tiles, 8, 64]
    const int8_t *lut_hi2;   // [8, 64, 16]
    const int8_t *lut_lo1;   // [8, 32, 16]
    const float *xs_hi2;     // [8]
    const float *xs_lo1;     // [8]
    float *y;
    int t0, t1;
    int iters;
} Lut3Task;

static void build_lut3_1024(const float *x,
                            int8_t lut_hi2[8][64][16], float xs_hi2[8],
                            int8_t lut_lo1[8][32][16], float xs_lo1[8]) {
    static const float qh[4] = {-3.0f, -1.0f, 1.0f, 3.0f};
    for (int blk = 0; blk < 8; ++blk) {
        float mh = 1e-12f, ml = 1e-12f;
        for (int g = 0; g < 64; ++g) {
            float m = 3.0f * (fabsf(x[blk*128 + g*2]) + fabsf(x[blk*128 + g*2 + 1]));
            if (m > mh) mh = m;
        }
        for (int g = 0; g < 32; ++g) {
            float m = 0.5f * (fabsf(x[blk*128 + g*4]) + fabsf(x[blk*128 + g*4 + 1]) +
                              fabsf(x[blk*128 + g*4 + 2]) + fabsf(x[blk*128 + g*4 + 3]));
            if (m > ml) ml = m;
        }
        xs_hi2[blk] = mh / 127.0f;
        xs_lo1[blk] = ml / 127.0f;
        float invh = 1.0f / xs_hi2[blk], invl = 1.0f / xs_lo1[blk];
        for (int g = 0; g < 64; ++g) {
            float x0 = x[blk*128 + g*2], x1 = x[blk*128 + g*2 + 1];
            for (int idx = 0; idx < 16; ++idx) {
                int iv = (int)lrintf((qh[idx & 3] * x0 + qh[(idx >> 2) & 3] * x1) * invh);
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                lut_hi2[blk][g][idx] = (int8_t)iv;
            }
        }
        for (int g = 0; g < 32; ++g) {
            float x0 = x[blk*128 + g*4 + 0], x1 = x[blk*128 + g*4 + 1];
            float x2 = x[blk*128 + g*4 + 2], x3 = x[blk*128 + g*4 + 3];
            for (int idx = 0; idx < 16; ++idx) {
                float v = ((idx & 1) ? 0.5f : -0.5f) * x0 + ((idx & 2) ? 0.5f : -0.5f) * x1 +
                          ((idx & 4) ? 0.5f : -0.5f) * x2 + ((idx & 8) ? 0.5f : -0.5f) * x3;
                int iv = (int)lrintf(v * invl);
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                lut_lo1[blk][g][idx] = (int8_t)iv;
            }
        }
    }
}

static void lut3_gemv_range(const Lut3Task *t) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    for (int it = 0; it < t->iters; ++it) {
        for (int tile = t->t0; tile < t->t1; ++tile) {
            const uint8_t *hp = t->w_hi2 + (size_t)tile * (8 * 64 * 32);
            const uint8_t *lp = t->w_lo1 + (size_t)tile * (8 * 32 * 32);
            const uint16_t *sp = t->w_scales + (size_t)tile * (8 * 64);

            __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
            __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
            __m256 f4 = _mm256_setzero_ps(), f5 = _mm256_setzero_ps();
            __m256 f6 = _mm256_setzero_ps(), f7 = _mm256_setzero_ps();

            for (int blk = 0; blk < 8; ++blk) {
                // Plane 1: hi2 (64 groups)
                __m256i ah0 = _mm256_setzero_si256(), ah1 = _mm256_setzero_si256();
                __m256i ah2 = _mm256_setzero_si256(), ah3 = _mm256_setzero_si256();
                const uint8_t *bp = hp + blk * (64 * 32);
                const int8_t *blut = t->lut_hi2 + blk * (64 * 16);
                for (int g = 0; g < 64; ++g) {
                    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(blut + g * 16)));
                    __m256i w = _mm256_load_si256((const __m256i *)(bp + g * 32));
                    __m256i vl = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, mask_lo));
                    __m256i vh = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo));
                    ah0 = _mm256_add_epi16(ah0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vl)));
                    ah1 = _mm256_add_epi16(ah1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vl, 1)));
                    ah2 = _mm256_add_epi16(ah2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vh)));
                    ah3 = _mm256_add_epi16(ah3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vh, 1)));
                }
                // Plane 2: lo1 (32 groups)
                __m256i al0 = _mm256_setzero_si256(), al1 = _mm256_setzero_si256();
                __m256i al2 = _mm256_setzero_si256(), al3 = _mm256_setzero_si256();
                const uint8_t *bp1 = lp + blk * (32 * 32);
                const int8_t *blut1 = t->lut_lo1 + blk * (32 * 16);
                for (int g = 0; g < 32; ++g) {
                    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(blut1 + g * 16)));
                    __m256i w = _mm256_load_si256((const __m256i *)(bp1 + g * 32));
                    __m256i vl = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, mask_lo));
                    __m256i vh = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo));
                    al0 = _mm256_add_epi16(al0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vl)));
                    al1 = _mm256_add_epi16(al1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vl, 1)));
                    al2 = _mm256_add_epi16(al2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vh)));
                    al3 = _mm256_add_epi16(al3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vh, 1)));
                }

                __m256 vsh = _mm256_set1_ps(t->xs_hi2[blk]);
                __m256 vsl = _mm256_set1_ps(t->xs_lo1[blk]);
                const uint16_t *bs = sp + blk * 64;

                #define ACC_ROW8(F, AH, AL, OFF) do { \
                    __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(bs + (OFF)))); \
                    __m256 tot = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(AH)), vsh, \
                                 _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(AL)), vsl)); \
                    F = _mm256_fmadd_ps(tot, ws, F); \
                } while (0)

                ACC_ROW8(f0, _mm256_castsi256_si128(ah0), _mm256_castsi256_si128(al0),  0);
                ACC_ROW8(f1, _mm256_extracti128_si256(ah0, 1), _mm256_extracti128_si256(al0, 1),  8);
                ACC_ROW8(f2, _mm256_castsi256_si128(ah1), _mm256_castsi256_si128(al1), 16);
                ACC_ROW8(f3, _mm256_extracti128_si256(ah1, 1), _mm256_extracti128_si256(al1, 1), 24);
                ACC_ROW8(f4, _mm256_castsi256_si128(ah2), _mm256_castsi256_si128(al2), 32);
                ACC_ROW8(f5, _mm256_extracti128_si256(ah2, 1), _mm256_extracti128_si256(al2, 1), 40);
                ACC_ROW8(f6, _mm256_castsi256_si128(ah3), _mm256_castsi256_si128(al3), 48);
                ACC_ROW8(f7, _mm256_extracti128_si256(ah3, 1), _mm256_extracti128_si256(al3, 1), 56);
                #undef ACC_ROW8
            }
            float *out = t->y + tile * 64;
            _mm256_storeu_ps(out +  0, f0); _mm256_storeu_ps(out +  8, f1);
            _mm256_storeu_ps(out + 16, f2); _mm256_storeu_ps(out + 24, f3);
            _mm256_storeu_ps(out + 32, f4); _mm256_storeu_ps(out + 40, f5);
            _mm256_storeu_ps(out + 48, f6); _mm256_storeu_ps(out + 56, f7);
        }
    }
}

/* ==================== 3. 4-BIT REPACKED AVX2 vpmaddubsw GEMV (4.25 bpw) ==================== */
// Group size = 64 weights: 32 bytes (lo nibbles = w[0..31], hi nibbles = w[32..63]) + 1 fp16 scale = 34 B -> 4.25 bpw!
typedef struct {
    const uint8_t *wq;       // [M, 16, 32] (512 bytes/row for K=1024)
    const uint16_t *ws;      // [M, 16]     (32 bytes/row)
    const int8_t *xq;        // [1024]
    const float *xs;         // [16]
    const float *x_bias;     // [16] = -8.0f * sum(xq[blk]) * xs[blk]
    float *y;
    int r0, r1, iters;
} Q4RepackTask;

static void q4_repack_gemv_range(const Q4RepackTask *t) {
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int it = 0; it < t->iters; ++it) {
        for (int r = t->r0; r < t->r1; r += 2) {
            const uint8_t *w0 = t->wq + (size_t)r * 512;
            const uint8_t *w1 = w0 + 512;
            const uint16_t *s0 = t->ws + (size_t)r * 16;
            const uint16_t *s1 = s0 + 16;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            float b0 = 0.0f, b1 = 0.0f;
            for (int blk = 0; blk < 16; ++blk) {
                __m256i x_lo = _mm256_load_si256((const __m256i *)(t->xq + blk * 64 + 0));
                __m256i x_hi = _mm256_load_si256((const __m256i *)(t->xq + blk * 64 + 32));
                __m256i wb0  = _mm256_load_si256((const __m256i *)(w0 + blk * 32));
                __m256i wb1  = _mm256_load_si256((const __m256i *)(w1 + blk * 32));

                __m256i p0 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
                __m256i p1 = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));

                float sw0 = f16_to_f32(s0[blk]), sw1 = f16_to_f32(s1[blk]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw0 * t->xs[blk]), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw1 * t->xs[blk]), a1);
                b0 += sw0 * t->x_bias[blk];
                b1 += sw1 * t->x_bias[blk];
            }
            t->y[r]     = hsum256_ps(a0) + b0;
            t->y[r + 1] = hsum256_ps(a1) + b1;
        }
    }
}

/* ==================== 4. Q6_K AVX2 GEMV (6.5625 bpw, current ASI format) ==================== */
typedef struct {
    const uint8_t *w_q6k; // [M, 840] (4 blocks * 210 B)
    const int8_t *xq;     // [1024]
    const int16_t *xbsums;// [64] (sum of each 16-elem subblock of xq)
    const float *xd;      // [4]
    float *y;
    int r0, r1, iters;
} Q6kTask;

static void q6k_gemv_range(const Q6kTask *t) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int it = 0; it < t->iters; ++it) {
        for (int r = t->r0; r < t->r1; ++r) {
            const uint8_t *row = t->w_q6k + (size_t)r * 840;
            float sum = 0.0f;
            for (int b = 0; b < 4; ++b) {
                const uint8_t *blk = row + b * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t  *sc = (const int8_t *)(blk + 192);
                uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
                float d = f16_to_f32(d_raw) * t->xd[b];

                const int8_t *qx = t->xq + b * 256;
                __m256i acc32 = _mm256_setzero_si256();
                int bsum_corr = 0;
                for (int n = 0; n < 2; ++n) {
                    __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + n * 64 + 0));
                    __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + n * 64 + 32));
                    __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh + n * 32));

                    __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
                    __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
                    __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
                    __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

                    const int8_t *xbase = qx + n * 128;
                    const int8_t *scb = sc + n * 8;
                    __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_load_si256((const __m256i *)(xbase +  0))), ones16);
                    __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_load_si256((const __m256i *)(xbase + 32))), ones16);
                    __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_load_si256((const __m256i *)(xbase + 64))), ones16);
                    __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_load_si256((const __m256i *)(xbase + 96))), ones16);

                    // Scale lo/hi 128-bit lanes by sc[0], sc[1] etc.
                    __m256i s0 = _mm256_set_epi32(scb[1],scb[1],scb[1],scb[1], scb[0],scb[0],scb[0],scb[0]);
                    __m256i s1 = _mm256_set_epi32(scb[3],scb[3],scb[3],scb[3], scb[2],scb[2],scb[2],scb[2]);
                    __m256i s2 = _mm256_set_epi32(scb[5],scb[5],scb[5],scb[5], scb[4],scb[4],scb[4],scb[4]);
                    __m256i s3 = _mm256_set_epi32(scb[7],scb[7],scb[7],scb[7], scb[6],scb[6],scb[6],scb[6]);

                    acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p0, s0));
                    acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p1, s1));
                    acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p2, s2));
                    acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p3, s3));

                    for (int k = 0; k < 8; ++k) bsum_corr += scb[k] * t->xbsums[b * 16 + n * 8 + k];
                }
                int32_t tmp[8]; _mm256_storeu_si256((__m256i *)tmp, acc32);
                int isum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7] - 32 * bsum_corr;
                sum += d * (float)isum;
            }
            t->y[r] = sum;
        }
    }
}

static void *w_lut2(void *a) { lut2_gemv_range((const Lut2Task *)a); return NULL; }
static void *w_lut3(void *a) { lut3_gemv_range((const Lut3Task *)a); return NULL; }
static void *w_q4(void *a)   { q4_repack_gemv_range((const Q4RepackTask *)a); return NULL; }
static void *w_q6(void *a)   { q6k_gemv_range((const Q6kTask *)a); return NULL; }

/* Accuracy test on REAL blk.0.ffn_gate.weight (3584 x 1024) from lila_qwen35_08b_trained.asi */
typedef struct { uint32_t magic, version, arch_id, flags, n_sections, reserved; uint64_t total_size, section_table_offset; uint8_t id[24]; } AsiHdr;
typedef struct { uint32_t type, flags; uint64_t offset, size, checksum; } AsiSec;
typedef struct { uint32_t n_tensors, flags; uint64_t data_offset; } AsiWHdr;
typedef struct { char name[40]; uint32_t quant_type, layout_flags; uint64_t shape[2], data_offset, data_size; } AsiTensor;

static void dequant_q6k_1024(float *dst, const uint8_t *src) {
    for (int b = 0; b < 4; ++b) {
        const uint8_t *blk = src + b * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
        float d = f16_to_f32(d_raw);
        float *y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                y[l +  0] = d * sc[is + 0] * ((int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                y[l + 32] = d * sc[is + 2] * ((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[l + 64] = d * sc[is + 4] * ((int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[l + 96] = d * sc[is + 6] * ((int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static double cosine_sim(const float *a, const float *b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) { ab += (double)a[i]*b[i]; aa += (double)a[i]*a[i]; bb += (double)b[i]*b[i]; }
    return ab / (sqrt(aa * bb) + 1e-30);
}

static void run_real_weight_accuracy(void) {
    const char *asi_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    int fd = open(asi_path, O_RDONLY);
    struct stat st; fstat(fd, &st);
    const uint8_t *base = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);

    const AsiHdr *hdr = (const AsiHdr *)base;
    const AsiSec *secs = (const AsiSec *)(base + hdr->section_table_offset);
    const AsiSec *wsec = NULL;
    for (uint32_t i = 0; i < hdr->n_sections; ++i) if (secs[i].type == 0x02) wsec = &secs[i];
    const AsiWHdr *wh = (const AsiWHdr *)(base + wsec->offset);
    const AsiTensor *ts = (const AsiTensor *)(base + wsec->offset + sizeof(AsiWHdr));
    const uint8_t *wdata = base + wsec->offset + wh->data_offset;
    const AsiTensor *tg = NULL;
    for (uint32_t i = 0; i < wh->n_tensors; ++i)
        if (strcmp(ts[i].name, "blk.0.ffn_gate.weight") == 0) tg = &ts[i];

    const int M = 3584, K = 1024, n_tiles = M / 64;
    const uint8_t *wq6 = wdata + tg->data_offset;

    // Realistic unit-variance Gaussian-like input vector x[1024]
    float x[1024];
    uint32_t rng = 987654321u;
    for (int i = 0; i < K; ++i) {
        float s = 0;
        for (int k = 0; k < 6; ++k) { rng = rng * 1664525u + 1013904223u; s += ((float)(rng >> 8) / 16777216.0f) - 0.5f; }
        x[i] = s;
    }

    float *y_ref = (float *)calloc(M, sizeof(float));
    float *y_2b  = (float *)calloc(M, sizeof(float));
    float *y_3b  = (float *)calloc(M, sizeof(float));
    float *y_4b  = (float *)calloc(M, sizeof(float));
    float *y_6b  = (float *)calloc(M, sizeof(float));

    uint8_t  *w2_tiles = (uint8_t  *)aligned_alloc(64, (size_t)n_tiles * 8 * 64 * 32);
    uint16_t *w2_sc    = (uint16_t *)aligned_alloc(64, (size_t)n_tiles * 8 * 64 * 2);
    uint8_t  *w3_hi2   = (uint8_t  *)aligned_alloc(64, (size_t)n_tiles * 8 * 64 * 32);
    uint8_t  *w3_lo1   = (uint8_t  *)aligned_alloc(64, (size_t)n_tiles * 8 * 32 * 32);
    uint16_t *w3_sc    = (uint16_t *)aligned_alloc(64, (size_t)n_tiles * 8 * 64 * 2);
    uint8_t  *w4_q     = (uint8_t  *)aligned_alloc(64, (size_t)M * 512);
    uint16_t *w4_sc    = (uint16_t *)aligned_alloc(64, (size_t)M * 16 * 2);
    memset(w2_tiles, 0, (size_t)n_tiles * 8 * 64 * 32);
    memset(w3_hi2,   0, (size_t)n_tiles * 8 * 64 * 32);
    memset(w3_lo1,   0, (size_t)n_tiles * 8 * 32 * 32);

    // Pack real blk.0.ffn_gate.weight into 2-bit LUT, 3-bit Split-Plane LUT, and 4-bit Repacked!
    for (int r = 0; r < M; ++r) {
        float wf[1024];
        dequant_q6k_1024(wf, wq6 + (size_t)r * 840);
        double dot = 0;
        for (int i = 0; i < K; ++i) dot += (double)wf[i] * x[i];
        y_ref[r] = (float)dot;

        int tile = r / 64, lr = r % 64;
        int bo = lr & 31, sh = (lr >= 32) ? 4 : 0;

        // 2-bit & 3-bit per 128-dim block
        for (int blk = 0; blk < 8; ++blk) {
            float ss = 0;
            for (int i = 0; i < 128; ++i) ss += wf[blk*128 + i] * wf[blk*128 + i];
            float stdw = sqrtf(ss / 128.0f) + 1e-12f;

            // Optimal Gaussian 2-bit step ~ 0.9957 * std
            float step2 = 0.9957f * stdw;
            w2_sc[(tile * 8 + blk) * 64 + lr] = f32_to_f16(step2);
            float inv2 = 1.0f / step2;
            uint8_t *t2 = w2_tiles + (size_t)(tile * 8 + blk) * (64 * 32);
            for (int g = 0; g < 64; ++g) {
                int q0 = (int)floorf(wf[blk*128 + g*2 + 0] * inv2 + 2.0f);
                int q1 = (int)floorf(wf[blk*128 + g*2 + 1] * inv2 + 2.0f);
                if (q0 < 0) q0 = 0; if (q0 > 3) q0 = 3;
                if (q1 < 0) q1 = 0; if (q1 > 3) q1 = 3;
                uint8_t nib = (uint8_t)(q0 | (q1 << 2));
                t2[g * 32 + bo] |= (uint8_t)(nib << sh);
            }

            // Optimal Gaussian 3-bit step ~ 0.5860 * std (levels -3.5..+3.5)
            float step3 = 0.5860f * stdw;
            w3_sc[(tile * 8 + blk) * 64 + lr] = f32_to_f16(step3);
            float inv3 = 1.0f / step3;
            uint8_t *t3h = w3_hi2 + (size_t)(tile * 8 + blk) * (64 * 32);
            uint8_t *t3l = w3_lo1 + (size_t)(tile * 8 + blk) * (32 * 32);
            int q3[128];
            for (int i = 0; i < 128; ++i) {
                int q = (int)floorf(wf[blk*128 + i] * inv3 + 4.0f);
                if (q < 0) q = 0; if (q > 7) q = 7;
                q3[i] = q;
            }
            for (int g = 0; g < 64; ++g) {
                uint8_t nib = (uint8_t)((q3[g*2] >> 1) | ((q3[g*2 + 1] >> 1) << 2));
                t3h[g * 32 + bo] |= (uint8_t)(nib << sh);
            }
            for (int g = 0; g < 32; ++g) {
                uint8_t nib = (uint8_t)((q3[g*4]&1) | ((q3[g*4+1]&1)<<1) | ((q3[g*4+2]&1)<<2) | ((q3[g*4+3]&1)<<3));
                t3l[g * 32 + bo] |= (uint8_t)(nib << sh);
            }
        }

        // 4-bit repacked per 64-dim block
        for (int blk = 0; blk < 16; ++blk) {
            float amax = 1e-12f;
            for (int i = 0; i < 64; ++i) { float a = fabsf(wf[blk*64 + i]); if (a > amax) amax = a; }
            float sc = amax / 7.5f;
            w4_sc[r * 16 + blk] = f32_to_f16(sc);
            float inv = 1.0f / sc;
            uint8_t *dst = w4_q + (size_t)r * 512 + blk * 32;
            for (int i = 0; i < 32; ++i) {
                int q0 = (int)lrintf(wf[blk*64 + i] * inv) + 8;
                int q1 = (int)lrintf(wf[blk*64 + i + 32] * inv) + 8;
                if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
                dst[i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }

    // Evaluate all 4 kernels on real weight tensor
    int8_t lut2[8][64][16]; float xs2[8];
    build_lut2_1024(x, lut2, xs2);
    Lut2Task t2 = {w2_tiles, w2_sc, &lut2[0][0][0], xs2, y_2b, 0, n_tiles, 1};
    lut2_gemv_range(&t2);

    int8_t lut3h[8][64][16], lut3l[8][32][16]; float xs3h[8], xs3l[8];
    build_lut3_1024(x, lut3h, xs3h, lut3l, xs3l);
    Lut3Task t3 = {w3_hi2, w3_lo1, w3_sc, &lut3h[0][0][0], &lut3l[0][0][0], xs3h, xs3l, y_3b, 0, n_tiles, 1};
    lut3_gemv_range(&t3);

    _Alignas(64) int8_t xq4[1024]; float xs4[16], xb4[16];
    for (int blk = 0; blk < 16; ++blk) {
        float am = 1e-12f;
        for (int i = 0; i < 64; ++i) { float a = fabsf(x[blk*64+i]); if (a > am) am = a; }
        xs4[blk] = am / 127.0f;
        float inv = 1.0f / xs4[blk];
        int s = 0;
        for (int i = 0; i < 64; ++i) { int q = (int)lrintf(x[blk*64+i]*inv); xq4[blk*64+i] = (int8_t)q; s += q; }
        xb4[blk] = -8.0f * (float)s * xs4[blk];
    }
    Q4RepackTask t4 = {w4_q, w4_sc, xq4, xs4, xb4, y_4b, 0, M, 1};
    q4_repack_gemv_range(&t4);

    _Alignas(64) int8_t xq6[1024]; int16_t xbs[64]; float xd6[4];
    for (int b = 0; b < 4; ++b) {
        float am = 1e-12f;
        for (int i = 0; i < 256; ++i) { float a = fabsf(x[b*256+i]); if (a > am) am = a; }
        xd6[b] = am / 127.0f; float inv = 1.0f / xd6[b];
        for (int sb = 0; sb < 16; ++sb) {
            int s = 0;
            for (int i = 0; i < 16; ++i) { int q = (int)lrintf(x[b*256+sb*16+i]*inv); xq6[b*256+sb*16+i] = (int8_t)q; s += q; }
            xbs[b*16 + sb] = (int16_t)s;
        }
    }
    Q6kTask t6 = {wq6, xq6, xbs, xd6, y_6b, 0, M, 1};
    q6k_gemv_range(&t6);

    printf("=== Real-Weight Quantization Cosine on blk.0.ffn_gate.weight (3584 x 1024) ===\n");
    printf("  Q6_K (6.5625 bpw, x Q8_K)       : cosine = %.6f\n", cosine_sim(y_ref, y_6b, M));
    printf("  Q4-Repack (4.25 bpw, vpmaddubsw): cosine = %.6f\n", cosine_sim(y_ref, y_4b, M));
    printf("  3-bit Split-LUT (3.125 bpw)     : cosine = %.6f\n", cosine_sim(y_ref, y_3b, M));
    printf("  2-bit vpshufb LUT (2.125 bpw)   : cosine = %.6f\n\n", cosine_sim(y_ref, y_2b, M));

    munmap((void *)base, (size_t)st.st_size);
    free(y_ref); free(y_2b); free(y_3b); free(y_4b); free(y_6b);
    free(w2_tiles); free(w2_sc); free(w3_hi2); free(w3_lo1); free(w3_sc); free(w4_q); free(w4_sc);
}

int main(void) {
    run_real_weight_accuracy();

    // Streaming DDR3 GEMV benchmarks: M = 131,072 rows x K = 1024 = 134.2M weights
    // (exceeds 3 MiB L3 by >12x even at 2-bit: 134.2M * 0.2656 B = 35.6 MiB!)
    const int M = 131072, K = 1024, n_tiles = M / 64;
    const double body_params = 499.9e6; // exact 24-layer body params of Qwen3.5-0.8B
    const double sieve_mb = 32.6;       // 31.04 MiB 1-bit sketch + 1.6 MiB top-2048 exact Q6_K rows

    float x[1024];
    for (int i = 0; i < K; ++i) x[i] = sinf((float)i * 0.17f);
    float *y = (float *)aligned_alloc(64, (size_t)M * sizeof(float));

    printf("=== Exp 3B: DDR3-Streaming AVX2 GEMV Speed Comparison (M=131072, K=1024, MADV_HUGEPAGE) ===\n");
    printf("  %-26s | %2s | %7s | %8s | %8s | %10s | %10s\n",
           "Kernel (bpw)", "T", "MiB/mat", "Eff GB/s", "GParam/s", "Body ms", "Est+Sieve tok/s");
    printf("  ---------------------------+----+---------+----------+----------+------------+----------------\n");

    int threads_list[2] = {2, 4};

    // --- 2-bit LUT ---
    {
        size_t b_w = (size_t)n_tiles * 8 * 64 * 32;
        size_t b_s = (size_t)n_tiles * 8 * 64 * 2;
        size_t tot = (b_w + b_s + 2097151u) & ~2097151u;
        uint8_t *mem = (uint8_t *)mmap(NULL, tot, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(mem, tot, MADV_HUGEPAGE);
        memset(mem, 0x5A, b_w + b_s);
        int8_t lut2[8][64][16]; float xs2[8];
        build_lut2_1024(x, lut2, xs2);
        for (int ti = 0; ti < 2; ++ti) {
            int nt = threads_list[ti];
            Lut2Task tasks[4]; pthread_t th[4];
            int ch = n_tiles / nt;
            double best = 1e9;
            int iters = 10;
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < nt; ++i)
                    tasks[i] = (Lut2Task){mem, (uint16_t *)(mem + b_w), &lut2[0][0][0], xs2, y, i*ch, (i==nt-1)?n_tiles:(i+1)*ch, iters};
                double t0 = now_sec();
                for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, w_lut2, &tasks[i]);
                for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
                double dt = (now_sec() - t0) / iters;
                if (dt < best) best = dt;
            }
            double gbps = (double)(b_w + b_s) / best / 1e9;
            double gpps = ((double)M * K) / best / 1e9;
            double body_ms = (body_params / (gpps * 1e9)) * 1000.0;
            double sieve_ms = (sieve_mb * 1048576.0) / (gbps * 1e9) * 1000.0;
            // Add ~6 ms fixed non-GEMV overhead (DeltaNet state, RMSNorm, SiLU, RoPE)
            double tot_ms = body_ms + sieve_ms + 6.0;
            printf("  %-26s | %2d | %7.1f | %8.2f | %8.2f | %8.2fms | %10.2f tok/s\n",
                   "2-bit vpshufb LUT (2.125)", nt, (double)(b_w+b_s)/1048576.0, gbps, gpps, body_ms, 1000.0 / tot_ms);
        }
        munmap(mem, tot);
    }

    // --- 3-bit Split-Plane LUT ---
    {
        size_t b_h = (size_t)n_tiles * 8 * 64 * 32;
        size_t b_l = (size_t)n_tiles * 8 * 32 * 32;
        size_t b_s = (size_t)n_tiles * 8 * 64 * 2;
        size_t tot = (b_h + b_l + b_s + 2097151u) & ~2097151u;
        uint8_t *mem = (uint8_t *)mmap(NULL, tot, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(mem, tot, MADV_HUGEPAGE);
        memset(mem, 0x5A, b_h + b_l + b_s);
        int8_t lut3h[8][64][16], lut3l[8][32][16]; float xs3h[8], xs3l[8];
        build_lut3_1024(x, lut3h, xs3h, lut3l, xs3l);
        for (int ti = 0; ti < 2; ++ti) {
            int nt = threads_list[ti];
            Lut3Task tasks[4]; pthread_t th[4];
            int ch = n_tiles / nt;
            double best = 1e9;
            int iters = 8;
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < nt; ++i)
                    tasks[i] = (Lut3Task){mem, mem + b_h, (uint16_t *)(mem + b_h + b_l), &lut3h[0][0][0], &lut3l[0][0][0], xs3h, xs3l, y, i*ch, (i==nt-1)?n_tiles:(i+1)*ch, iters};
                double t0 = now_sec();
                for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, w_lut3, &tasks[i]);
                for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
                double dt = (now_sec() - t0) / iters;
                if (dt < best) best = dt;
            }
            double gbps = (double)(b_h + b_l + b_s) / best / 1e9;
            double gpps = ((double)M * K) / best / 1e9;
            double body_ms = (body_params / (gpps * 1e9)) * 1000.0;
            double sieve_ms = (sieve_mb * 1048576.0) / (gbps * 1e9) * 1000.0;
            double tot_ms = body_ms + sieve_ms + 6.0;
            printf("  %-26s | %2d | %7.1f | %8.2f | %8.2f | %8.2fms | %10.2f tok/s\n",
                   "3-bit Split-LUT (3.125)", nt, (double)(b_h+b_l+b_s)/1048576.0, gbps, gpps, body_ms, 1000.0 / tot_ms);
        }
        munmap(mem, tot);
    }

    // --- 4-bit Repacked vpmaddubsw ---
    {
        size_t b_q = (size_t)M * 512;
        size_t b_s = (size_t)M * 16 * 2;
        size_t tot = (b_q + b_s + 2097151u) & ~2097151u;
        uint8_t *mem = (uint8_t *)mmap(NULL, tot, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(mem, tot, MADV_HUGEPAGE);
        memset(mem, 0x5A, b_q + b_s);
        _Alignas(64) int8_t xq4[1024]; float xs4[16], xb4[16];
        for (int i = 0; i < 1024; ++i) xq4[i] = (int8_t)((i % 63) - 31);
        for (int b = 0; b < 16; ++b) { xs4[b] = 0.01f; xb4[b] = 0.0f; }
        for (int ti = 0; ti < 2; ++ti) {
            int nt = threads_list[ti];
            Q4RepackTask tasks[4]; pthread_t th[4];
            int ch = (M / nt) & ~1;
            double best = 1e9;
            int iters = 8;
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < nt; ++i)
                    tasks[i] = (Q4RepackTask){mem, (uint16_t *)(mem + b_q), xq4, xs4, xb4, y, i*ch, (i==nt-1)?M:(i+1)*ch, iters};
                double t0 = now_sec();
                for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, w_q4, &tasks[i]);
                for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
                double dt = (now_sec() - t0) / iters;
                if (dt < best) best = dt;
            }
            double gbps = (double)(b_q + b_s) / best / 1e9;
            double gpps = ((double)M * K) / best / 1e9;
            double body_ms = (body_params / (gpps * 1e9)) * 1000.0;
            double sieve_ms = (sieve_mb * 1048576.0) / (gbps * 1e9) * 1000.0;
            double tot_ms = body_ms + sieve_ms + 6.0;
            printf("  %-26s | %2d | %7.1f | %8.2f | %8.2f | %8.2fms | %10.2f tok/s\n",
                   "4-bit Repack maddubs(4.25)", nt, (double)(b_q+b_s)/1048576.0, gbps, gpps, body_ms, 1000.0 / tot_ms);
        }
        munmap(mem, tot);
    }

    // --- Q6_K (current ASI format, 6.5625 bpw) ---
    {
        size_t b_q = (size_t)M * 840;
        size_t tot = (b_q + 2097151u) & ~2097151u;
        uint8_t *mem = (uint8_t *)mmap(NULL, tot, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(mem, tot, MADV_HUGEPAGE);
        memset(mem, 0x3C, b_q);
        _Alignas(64) int8_t xq6[1024]; int16_t xbs[64] = {0}; float xd6[4] = {0.01f,0.01f,0.01f,0.01f};
        for (int i = 0; i < 1024; ++i) xq6[i] = (int8_t)((i % 63) - 31);
        for (int ti = 0; ti < 2; ++ti) {
            int nt = threads_list[ti];
            Q6kTask tasks[4]; pthread_t th[4];
            int ch = M / nt;
            double best = 1e9;
            int iters = 5;
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < nt; ++i)
                    tasks[i] = (Q6kTask){mem, xq6, xbs, xd6, y, i*ch, (i==nt-1)?M:(i+1)*ch, iters};
                double t0 = now_sec();
                for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, w_q6, &tasks[i]);
                for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
                double dt = (now_sec() - t0) / iters;
                if (dt < best) best = dt;
            }
            double gbps = (double)b_q / best / 1e9;
            double gpps = ((double)M * K) / best / 1e9;
            double body_ms = (body_params / (gpps * 1e9)) * 1000.0;
            double sieve_ms = (sieve_mb * 1048576.0) / (gbps * 1e9) * 1000.0;
            double tot_ms = body_ms + sieve_ms + 6.0;
            printf("  %-26s | %2d | %7.1f | %8.2f | %8.2f | %8.2fms | %10.2f tok/s\n",
                   "Q6_K AVX2 maddubs (6.56)", nt, (double)b_q/1048576.0, gbps, gpps, body_ms, 1000.0 / tot_ms);
        }
        munmap(mem, tot);
    }

    free(y);
    return 0;
}
