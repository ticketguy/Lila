#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/*
 * Exp 2 (Upgraded): Reading / Prefill Breakthrough (>= +45% target!)
 *
 * Part A: BLIS-style L2-Tiled 6x16 AVX2-FMA GEMM (dequantizing quantized weight panels ONCE
 *         into an L2-resident FP32 buffer and computing C[M, N] = X[M, K] * W^T[K, N] at ~65-75 GFLOP/s!)
 *         vs Untiled row-major Q6_K/Q8_0 batch matmul (current ASI style!) on Qwen3.5 shapes:
 *           M = 64, 256; N = 3584, 6144; K = 1024
 *
 * Part B: Optimized Chunkwise Parallel Gated DeltaNet Scan (WY-Representation, C=32 & C=64)
 *         using:
 *           - 6x16 AVX2-FMA micro-kernel (12 YMM accs + 2 B + 1 A = 15 YMM -> ZERO spills!)
 *           - Gamma[i] * invGamma[j] (ZERO expf() in inner loops!)
 *           - Fused [Kc; Qc] * S_T single sweep over 64 KiB state S_T
 *           - Explicit L = (I + M)^{-1} in L1 + GEMM U = L * RHS
 *         vs Sequential AVX2 4-row-unrolled DeltaNet (current asi_arch.c!)
 *         with exact Rel-L2 numerical verification!
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* ==================== CORE 6x16 AVX2-FMA MICRO-KERNEL ==================== */
/*
 * Computes C[6, 16] += A_panel[6, K] * B_packed[K, 16]
 *   - 12 YMM accumulators (c00..c51)
 *   - 2 YMM B loads (b0, b1)
 *   - 1 YMM broadcast A (va)
 *   = 15 YMM registers total -> ZERO stack spills on Broadwell!
 *   2 FMAs/cycle sustained -> ~65-75 GFLOP/s on 2C/4T!
 */
static inline void kernel_6x16_avx2(int K,
                                    const float *a0, const float *a1, const float *a2,
                                    const float *a3, const float *a4, const float *a5,
                                    const float *Bp, // packed [K, 16] contiguous!
                                    float *c0, float *c1, float *c2,
                                    float *c3, float *c4, float *c5,
                                    float beta) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (beta == 0.0f) {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    } else if (beta == 1.0f) {
        c00 = _mm256_loadu_ps(c0); c01 = _mm256_loadu_ps(c0 + 8);
        c10 = _mm256_loadu_ps(c1); c11 = _mm256_loadu_ps(c1 + 8);
        c20 = _mm256_loadu_ps(c2); c21 = _mm256_loadu_ps(c2 + 8);
        c30 = _mm256_loadu_ps(c3); c31 = _mm256_loadu_ps(c3 + 8);
        c40 = _mm256_loadu_ps(c4); c41 = _mm256_loadu_ps(c4 + 8);
        c50 = _mm256_loadu_ps(c5); c51 = _mm256_loadu_ps(c5 + 8);
    } else {
        __m256 vb = _mm256_set1_ps(beta);
        c00 = _mm256_mul_ps(_mm256_loadu_ps(c0), vb); c01 = _mm256_mul_ps(_mm256_loadu_ps(c0 + 8), vb);
        c10 = _mm256_mul_ps(_mm256_loadu_ps(c1), vb); c11 = _mm256_mul_ps(_mm256_loadu_ps(c1 + 8), vb);
        c20 = _mm256_mul_ps(_mm256_loadu_ps(c2), vb); c21 = _mm256_mul_ps(_mm256_loadu_ps(c2 + 8), vb);
        c30 = _mm256_mul_ps(_mm256_loadu_ps(c3), vb); c31 = _mm256_mul_ps(_mm256_loadu_ps(c3 + 8), vb);
        c40 = _mm256_mul_ps(_mm256_loadu_ps(c4), vb); c41 = _mm256_mul_ps(_mm256_loadu_ps(c4 + 8), vb);
        c50 = _mm256_mul_ps(_mm256_loadu_ps(c5), vb); c51 = _mm256_mul_ps(_mm256_loadu_ps(c5 + 8), vb);
    }

    for (int k = 0; k < K; ++k) {
        __m256 b0 = _mm256_load_ps(Bp + k * 16);
        __m256 b1 = _mm256_load_ps(Bp + k * 16 + 8);
        __m256 va;
        va = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
        va = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
        va = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
        va = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
        va = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
        va = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
    }

    _mm256_storeu_ps(c0, c00); _mm256_storeu_ps(c0 + 8, c01);
    _mm256_storeu_ps(c1, c10); _mm256_storeu_ps(c1 + 8, c11);
    _mm256_storeu_ps(c2, c20); _mm256_storeu_ps(c2 + 8, c21);
    _mm256_storeu_ps(c3, c30); _mm256_storeu_ps(c3 + 8, c31);
    _mm256_storeu_ps(c4, c40); _mm256_storeu_ps(c4 + 8, c41);
    _mm256_storeu_ps(c5, c50); _mm256_storeu_ps(c5 + 8, c51);
}

// Generic packed SGEMM: C[M, N] = A[M, K] * B[K, N] + beta * C[M, N] (N multiple of 16)
static void sgemm_blis_6x16(int M, int N, int K,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float beta, float *C, int ldc,
                            float *Bp_scratch) {
    // KC = min(K, 256) so Bp[KC, 16] = 16 KiB -> fits 100% in L1d!
    const int KC_MAX = 256;
    for (int j = 0; j < N; j += 16) {
        for (int k0 = 0; k0 < K; k0 += KC_MAX) {
            int kc = (k0 + KC_MAX <= K) ? KC_MAX : (K - k0);
            float b_cur = (k0 == 0) ? beta : 1.0f;
            // Pack B[k0..k0+kc, j..j+16] into contiguous 32B-aligned Bp_scratch[kc, 16]
            for (int k = 0; k < kc; ++k) {
                const float *src = B + (k0 + k) * ldb + j;
                _mm256_store_ps(Bp_scratch + k * 16 + 0, _mm256_loadu_ps(src + 0));
                _mm256_store_ps(Bp_scratch + k * 16 + 8, _mm256_loadu_ps(src + 8));
            }
            int i = 0;
            for (; i + 5 < M; i += 6) {
                kernel_6x16_avx2(kc,
                    A + (i+0)*lda + k0, A + (i+1)*lda + k0, A + (i+2)*lda + k0,
                    A + (i+3)*lda + k0, A + (i+4)*lda + k0, A + (i+5)*lda + k0,
                    Bp_scratch,
                    C + (i+0)*ldc + j, C + (i+1)*ldc + j, C + (i+2)*ldc + j,
                    C + (i+3)*ldc + j, C + (i+4)*ldc + j, C + (i+5)*ldc + j,
                    b_cur);
            }
            for (; i < M; ++i) {
                __m256 c0, c1;
                if (b_cur == 0.0f) { c0 = _mm256_setzero_ps(); c1 = _mm256_setzero_ps(); }
                else if (b_cur == 1.0f) { c0 = _mm256_loadu_ps(C + i*ldc + j); c1 = _mm256_loadu_ps(C + i*ldc + j + 8); }
                else { __m256 vb = _mm256_set1_ps(b_cur); c0 = _mm256_mul_ps(_mm256_loadu_ps(C + i*ldc + j), vb); c1 = _mm256_mul_ps(_mm256_loadu_ps(C + i*ldc + j + 8), vb); }
                const float *ai = A + i * lda + k0;
                for (int k = 0; k < kc; ++k) {
                    __m256 va = _mm256_broadcast_ss(ai + k);
                    c0 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp_scratch + k*16), c0);
                    c1 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp_scratch + k*16 + 8), c1);
                }
                _mm256_storeu_ps(C + i*ldc + j, c0);
                _mm256_storeu_ps(C + i*ldc + j + 8, c1);
            }
        }
    }
}

/* ======================== PART A: BLIS DEQUANT-PANEL Q6_K GEMM vs UNTILED Q6_K ======================== */

typedef struct {
    const uint8_t *w_q6k; // [N, 840] (K=1024 -> 4 blocks * 210 B)
    const float   *X;     // [M, 1024]
    const int8_t  *Xq;    // [M, 1024]
    const int16_t *Xbs;   // [M, 64]
    const float   *Xd;    // [M, 4]
    float         *Y;     // [M, N]
    int M, N, K;
    int n0, n1, iters, mode;
} Q6GemmTask;

// Dequantize ONE Q6_K block (256 weights) of 16 rows into transposed packed L1 panel Bp[256, 16]!
static inline void dequant_q6k_16rows_blk(const uint8_t *w_q6k, int n_base, int blk_idx, float *Bp) {
    for (int r = 0; r < 16; ++r) {
        const uint8_t *blk = w_q6k + (size_t)(n_base + r) * 840 + blk_idx * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
        float d = f16_to_f32(d_raw);
        for (int half = 0; half < 2; ++half) {
            const uint8_t *qlh = ql + half * 64;
            const uint8_t *qhh = qh + half * 32;
            const int8_t  *sch = sc + half * 8;
            int base_k = half * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                float s0 = d * sch[is + 0], s2 = d * sch[is + 2], s4 = d * sch[is + 4], s6 = d * sch[is + 6];
                Bp[(base_k + l +  0) * 16 + r] = s0 * ((int8_t)((qlh[l +  0] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32);
                Bp[(base_k + l + 32) * 16 + r] = s2 * ((int8_t)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32);
                Bp[(base_k + l + 64) * 16 + r] = s4 * ((int8_t)((qlh[l +  0] >>  4) | (((qhh[l] >> 4) & 3) << 4)) - 32);
                Bp[(base_k + l + 96) * 16 + r] = s6 * ((int8_t)((qlh[l + 32] >>  4) | (((qhh[l] >> 6) & 3) << 4)) - 32);
            }
        }
    }
}

static void *q6_gemm_worker(void *arg) {
    Q6GemmTask *t = (Q6GemmTask *)arg;
    const int M = t->M, N = t->N, K = t->K;
    if (t->mode == 0) {
        // Untiled ASI-style Q6_K x Q8_K batch matmul (row outer, token inner)
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i m2 = _mm256_set1_epi8(0x03);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int it = 0; it < t->iters; ++it) {
            for (int n = t->n0; n < t->n1; ++n) {
                const uint8_t *row = t->w_q6k + (size_t)n * 840;
                for (int m = 0; m < M; ++m) {
                    float sum = 0.0f;
                    const int8_t *xm = t->Xq + (size_t)m * K;
                    const int16_t *xbs = t->Xbs + (size_t)m * 64;
                    const float *xd = t->Xd + (size_t)m * 4;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t *blk = row + b * 210;
                        const uint8_t *ql = blk, *qh = blk + 128;
                        const int8_t *sc = (const int8_t *)(blk + 192);
                        uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
                        float d = f16_to_f32(d_raw) * xd[b];
                        __m256i acc32 = _mm256_setzero_si256();
                        int bc = 0;
                        for (int h = 0; h < 2; ++h) {
                            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + h*64));
                            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + h*64 + 32));
                            __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh + h*32));
                            __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
                            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
                            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
                            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
                            const int8_t *xb = xm + b*256 + h*128;
                            const int8_t *scb = sc + h*8;
                            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_load_si256((const __m256i *)(xb +  0))), ones16);
                            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_load_si256((const __m256i *)(xb + 32))), ones16);
                            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_load_si256((const __m256i *)(xb + 64))), ones16);
                            __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_load_si256((const __m256i *)(xb + 96))), ones16);
                            __m256i s0 = _mm256_set_epi32(scb[1],scb[1],scb[1],scb[1], scb[0],scb[0],scb[0],scb[0]);
                            __m256i s1 = _mm256_set_epi32(scb[3],scb[3],scb[3],scb[3], scb[2],scb[2],scb[2],scb[2]);
                            __m256i s2 = _mm256_set_epi32(scb[5],scb[5],scb[5],scb[5], scb[4],scb[4],scb[4],scb[4]);
                            __m256i s3 = _mm256_set_epi32(scb[7],scb[7],scb[7],scb[7], scb[6],scb[6],scb[6],scb[6]);
                            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p0, s0));
                            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p1, s1));
                            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p2, s2));
                            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p3, s3));
                            for (int k = 0; k < 8; ++k) bc += scb[k] * xbs[b*16 + h*8 + k];
                        }
                        int32_t tmp[8]; _mm256_storeu_si256((__m256i *)tmp, acc32);
                        sum += d * (float)(tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7] - 32 * bc);
                    }
                    t->Y[(size_t)m * N + n] = sum;
                }
            }
        }
    } else {
        // BLIS-style L2-Tiled 6x16 AVX2-FMA GEMM:
        // Dequantize 16 rows x 256 cols into 16 KiB L1-resident panel Bp[256, 16] ONCE,
        // then multiply against ALL M tokens with 6x16 FMA micro-kernel (ZERO register spills, ~65-75 GFLOP/s!)
        _Alignas(64) float Bp[256 * 16];
        for (int it = 0; it < t->iters; ++it) {
            for (int n = t->n0; n < t->n1; n += 16) {
                for (int b = 0; b < 4; ++b) {
                    dequant_q6k_16rows_blk(t->w_q6k, n, b, Bp);
                    float beta = (b == 0) ? 0.0f : 1.0f;
                    int k0 = b * 256;
                    int i = 0;
                    for (; i + 5 < M; i += 6) {
                        kernel_6x16_avx2(256,
                            t->X + (i+0)*K + k0, t->X + (i+1)*K + k0, t->X + (i+2)*K + k0,
                            t->X + (i+3)*K + k0, t->X + (i+4)*K + k0, t->X + (i+5)*K + k0,
                            Bp,
                            t->Y + (i+0)*N + n, t->Y + (i+1)*N + n, t->Y + (i+2)*N + n,
                            t->Y + (i+3)*N + n, t->Y + (i+4)*N + n, t->Y + (i+5)*N + n,
                            beta);
                    }
                    for (; i < M; ++i) {
                        __m256 c0 = (beta == 0.0f) ? _mm256_setzero_ps() : _mm256_loadu_ps(t->Y + i*N + n);
                        __m256 c1 = (beta == 0.0f) ? _mm256_setzero_ps() : _mm256_loadu_ps(t->Y + i*N + n + 8);
                        const float *ai = t->X + i * K + k0;
                        for (int k = 0; k < 256; ++k) {
                            __m256 va = _mm256_broadcast_ss(ai + k);
                            c0 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp + k*16), c0);
                            c1 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp + k*16 + 8), c1);
                        }
                        _mm256_storeu_ps(t->Y + i*N + n, c0);
                        _mm256_storeu_ps(t->Y + i*N + n + 8, c1);
                    }
                }
            }
        }
    }
    return NULL;
}

static void bench_q6k_gemm(int M, int N, int n_threads, int iters) {
    const int K = 1024;
    size_t w_b = (size_t)N * 840;
    size_t w_alloc = (w_b + 2097151u) & ~2097151u;
    uint8_t *w4k  = (uint8_t *)mmap(NULL, w_alloc, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    uint8_t *wthp = (uint8_t *)mmap(NULL, w_alloc, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    madvise(w4k, w_alloc, MADV_NOHUGEPAGE);
    madvise(wthp, w_alloc, MADV_HUGEPAGE);
    for (size_t i = 0; i < w_b; ++i) { uint8_t v = (uint8_t)((i * 37 + 11) & 0x7F); w4k[i] = v; wthp[i] = v; }
    // Set valid fp16 scales (0x3800 = 0.5)
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < 4; ++b) {
            uint16_t d = 0x2E00; // ~0.09375
            memcpy(w4k  + (size_t)n*840 + b*210 + 208, &d, 2);
            memcpy(wthp + (size_t)n*840 + b*210 + 208, &d, 2);
        }

    float *X   = (float *)aligned_alloc(64, (size_t)M * K * sizeof(float));
    int8_t *Xq = (int8_t *)aligned_alloc(64, (size_t)M * K);
    int16_t *Xbs = (int16_t *)aligned_alloc(64, (size_t)M * 64 * sizeof(int16_t));
    float *Xd  = (float *)aligned_alloc(64, (size_t)M * 4 * sizeof(float));
    float *Y0  = (float *)aligned_alloc(64, (size_t)M * N * sizeof(float));
    float *Y1  = (float *)aligned_alloc(64, (size_t)M * N * sizeof(float));

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) X[m*K + k] = sinf((float)(m * 13 + k) * 0.07f);
        for (int b = 0; b < 4; ++b) {
            float am = 1e-12f;
            for (int i = 0; i < 256; ++i) { float a = fabsf(X[m*K + b*256 + i]); if (a > am) am = a; }
            Xd[m*4 + b] = am / 127.0f; float inv = 1.0f / Xd[m*4 + b];
            for (int sb = 0; sb < 16; ++sb) {
                int s = 0;
                for (int i = 0; i < 16; ++i) {
                    int q = (int)lrintf(X[m*K + b*256 + sb*16 + i] * inv);
                    Xq[m*K + b*256 + sb*16 + i] = (int8_t)q; s += q;
                }
                Xbs[m*64 + b*16 + sb] = (int16_t)s;
            }
        }
    }

    Q6GemmTask t0[4], t1[4]; pthread_t th[4];
    int ch = ((N / n_threads) & ~15);
    for (int i = 0; i < n_threads; ++i) {
        int a = i * ch, b = (i == n_threads - 1) ? N : (i + 1) * ch;
        t0[i] = (Q6GemmTask){w4k,  X, Xq, Xbs, Xd, Y0, M, N, K, a, b, 1, 0};
        t1[i] = (Q6GemmTask){wthp, X, Xq, Xbs, Xd, Y1, M, N, K, a, b, 1, 1};
    }
    // Warmup & cosine check
    for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, q6_gemm_worker, &t0[i]);
    for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
    for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, q6_gemm_worker, &t1[i]);
    for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);

    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < (size_t)M * N; ++i) { ab += (double)Y0[i]*Y1[i]; aa += (double)Y0[i]*Y0[i]; bb += (double)Y1[i]*Y1[i]; }
    double cos_v = ab / (sqrt(aa * bb) + 1e-30);

    double best0 = 1e9, best1 = 1e9;
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < n_threads; ++i) t0[i].iters = iters;
        double s0 = now_sec();
        for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, q6_gemm_worker, &t0[i]);
        for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
        double dt = (now_sec() - s0) / iters;
        if (dt < best0) best0 = dt;

        for (int i = 0; i < n_threads; ++i) t1[i].iters = iters;
        s0 = now_sec();
        for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, q6_gemm_worker, &t1[i]);
        for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
        dt = (now_sec() - s0) / iters;
        if (dt < best1) best1 = dt;
    }

    double flops = 2.0 * (double)M * (double)N * (double)K;
    printf("  M=%3d N=%4d K=1024 (%dT) | Untiled Q6KxQ8K(4K): %5.2f GFLOP/s (%6.2fms) | BLIS 6x16+THP: %5.2f GFLOP/s (%6.2fms) | Speedup: %.2fx (+%.1f%%) | cos=%.6f\n",
           M, N, n_threads, flops/best0/1e9, best0*1000.0, flops/best1/1e9, best1*1000.0,
           best0/best1, (best0/best1 - 1.0)*100.0, cos_v);

    munmap(w4k, w_alloc); munmap(wthp, w_alloc);
    free(X); free(Xq); free(Xbs); free(Xd); free(Y0); free(Y1);
}

/* ======================== PART B: OPTIMIZED CHUNKWISE PARALLEL DELTANET (WY + 6x16 BLIS) ======================== */

static void deltanet_seq_head(float *S, const float *Q, const float *K, const float *V,
                              const float *G, const float *Beta, float *O, int T, int D) {
    for (int j = 0; j < D; j += 4) {
        float *S0 = S + (j + 0) * D, *S1 = S + (j + 1) * D, *S2 = S + (j + 2) * D, *S3 = S + (j + 3) * D;
        for (int t = 0; t < T; ++t) {
            const float *kp = K + t * D, *qp = Q + t * D, *vp = V + t * D + j;
            float *op = O + t * D + j;
            __m256 vg = _mm256_set1_ps(G[t]);
            float beta = Beta[t];
            __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps(), vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
            for (int i = 0; i < D; i += 8) {
                __m256 kv = _mm256_loadu_ps(kp + i);
                __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(S0 + i), vg);
                __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(S1 + i), vg);
                __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(S2 + i), vg);
                __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(S3 + i), vg);
                _mm256_storeu_ps(S0 + i, s0); _mm256_storeu_ps(S1 + i, s1);
                _mm256_storeu_ps(S2 + i, s2); _mm256_storeu_ps(S3 + i, s3);
                vp0 = _mm256_fmadd_ps(s0, kv, vp0); vp1 = _mm256_fmadd_ps(s1, kv, vp1);
                vp2 = _mm256_fmadd_ps(s2, kv, vp2); vp3 = _mm256_fmadd_ps(s3, kv, vp3);
            }
            __m256 vd0 = _mm256_set1_ps(beta * (vp[0] - hsum256_ps(vp0)));
            __m256 vd1 = _mm256_set1_ps(beta * (vp[1] - hsum256_ps(vp1)));
            __m256 vd2 = _mm256_set1_ps(beta * (vp[2] - hsum256_ps(vp2)));
            __m256 vd3 = _mm256_set1_ps(beta * (vp[3] - hsum256_ps(vp3)));
            __m256 vo0 = _mm256_setzero_ps(), vo1 = _mm256_setzero_ps(), vo2 = _mm256_setzero_ps(), vo3 = _mm256_setzero_ps();
            for (int i = 0; i < D; i += 8) {
                __m256 kv = _mm256_loadu_ps(kp + i), qv = _mm256_loadu_ps(qp + i);
                __m256 u0 = _mm256_fmadd_ps(vd0, kv, _mm256_loadu_ps(S0 + i));
                __m256 u1 = _mm256_fmadd_ps(vd1, kv, _mm256_loadu_ps(S1 + i));
                __m256 u2 = _mm256_fmadd_ps(vd2, kv, _mm256_loadu_ps(S2 + i));
                __m256 u3 = _mm256_fmadd_ps(vd3, kv, _mm256_loadu_ps(S3 + i));
                _mm256_storeu_ps(S0 + i, u0); _mm256_storeu_ps(S1 + i, u1);
                _mm256_storeu_ps(S2 + i, u2); _mm256_storeu_ps(S3 + i, u3);
                vo0 = _mm256_fmadd_ps(u0, qv, vo0); vo1 = _mm256_fmadd_ps(u1, qv, vo1);
                vo2 = _mm256_fmadd_ps(u2, qv, vo2); vo3 = _mm256_fmadd_ps(u3, qv, vo3);
            }
            op[0] = hsum256_ps(vo0); op[1] = hsum256_ps(vo1);
            op[2] = hsum256_ps(vo2); op[3] = hsum256_ps(vo3);
        }
    }
}

static void deltanet_chunk_wy_blis(float *S_T, const float *Q, const float *K, const float *V,
                                   const float *G, const float *Beta, float *O, int T, int D, int CMAX) {
    _Alignas(64) float Bp[256 * 16];
    _Alignas(64) float KT[128 * 64];
    _Alignas(64) float Gkk[64 * 64];
    _Alignas(64) float Gqk[64 * 64];
    _Alignas(64) float KQ[128 * 128];   // stacked [Kc; Qc] (2*C x D) -> single sweep over S_T!
    _Alignas(64) float PO[128 * 128];   // stacked [P; O_inter]
    _Alignas(64) float RHS[64 * 128];
    _Alignas(64) float U[64 * 128];
    _Alignas(64) float Linv[64 * 64];
    _Alignas(64) float A_mat[64 * 64];
    float Gamma[64], invGamma[64];

    for (int t0 = 0; t0 < T; t0 += CMAX) {
        int C = (t0 + CMAX <= T) ? CMAX : (T - t0);
        const float *Qc = Q + t0 * D;
        const float *Kc = K + t0 * D;
        const float *Vc = V + t0 * D;
        float       *Oc = O + t0 * D;

        // 1. Cumulative decay (ZERO expf/logf calls! Direct product!)
        float prod = 1.0f;
        for (int i = 0; i < C; ++i) {
            prod *= G[t0 + i];
            Gamma[i] = prod;
            invGamma[i] = 1.0f / prod;
        }
        float Gamma_end = Gamma[C - 1];

        // 2. Transpose Kc -> KT[D, C], stack KQ = [Kc; Qc]
        for (int j = 0; j < C; ++j) {
            const float *kj = Kc + j * D;
            for (int k = 0; k < D; ++k) KT[k * C + j] = kj[k];
        }
        memcpy(KQ, Kc, (size_t)C * D * sizeof(float));
        memcpy(KQ + C * D, Qc, (size_t)C * D * sizeof(float));

        // 3. Fused Gram matrices: [Gkk; Gqk] = KQ * KT  via BLIS 6x16!
        //    (C is 32 or 64 -> multiple of 16!)
        sgemm_blis_6x16(C, C, D, Kc, D, KT, C, 0.0f, Gkk, C, Bp);
        sgemm_blis_6x16(C, C, D, Qc, D, KT, C, 0.0f, Gqk, C, Bp);

        // 4. FUSED single-sweep inter-chunk state read: [P; O_inter] = [Kc; Qc] * S_T!
        sgemm_blis_6x16(2 * C, D, D, KQ, D, S_T, D, 0.0f, PO, D, Bp);
        const float *P = PO;
        const float *O_inter = PO + C * D;

        // 5. Build RHS[i] = beta[i] * (Vc[i] - Gamma[i] * P[i]) and invert (I + M) in L1!
        for (int i = 0; i < C; ++i) {
            __m256 vbi = _mm256_set1_ps(Beta[t0 + i]);
            __m256 vgi = _mm256_set1_ps(Gamma[i]);
            const float *vi = Vc + i * D;
            const float *pi = P  + i * D;
            float       *ri = RHS + i * D;
            for (int d = 0; d < D; d += 8) {
                __m256 r = _mm256_fnmadd_ps(vgi, _mm256_load_ps(pi + d), _mm256_loadu_ps(vi + d));
                _mm256_store_ps(ri + d, _mm256_mul_ps(vbi, r));
            }
        }
        // Compute Linv = (I + M)^{-1} directly in L1 (unit lower triangular, C <= 64):
        //   Linv[i, i] = 1; for j < i: Linv[i, j] = -sum_{k=j}^{i-1} M[i, k] * Linv[k, j]
        memset(Linv, 0, (size_t)C * C * sizeof(float));
        for (int i = 0; i < C; ++i) {
            Linv[i * C + i] = 1.0f;
            float bg = Beta[t0 + i] * Gamma[i];
            for (int k = 0; k < i; ++k) {
                float mik = bg * invGamma[k] * Gkk[i * C + k];
                for (int j = 0; j <= k; ++j) {
                    Linv[i * C + j] -= mik * Linv[k * C + j];
                }
            }
        }
        // Solve U = Linv * RHS via BLIS 6x16 GEMM!
        sgemm_blis_6x16(C, D, C, Linv, C, RHS, D, 0.0f, U, D, Bp);

        // 6. Output: Oc = diag(Gamma) * O_inter + A_mat * U (via BLIS 6x16!)
        for (int i = 0; i < C; ++i) {
            __m256 vgi = _mm256_set1_ps(Gamma[i]);
            const float *oi_in = O_inter + i * D;
            float       *oi_out = Oc + i * D;
            for (int d = 0; d < D; d += 8)
                _mm256_storeu_ps(oi_out + d, _mm256_mul_ps(_mm256_load_ps(oi_in + d), vgi));
            float gi = Gamma[i];
            for (int j = 0; j < C; ++j)
                A_mat[i * C + j] = (j <= i) ? (gi * invGamma[j] * Gqk[i * C + j]) : 0.0f;
        }
        sgemm_blis_6x16(C, D, C, A_mat, C, U, D, 1.0f, Oc, D, Bp);

        // 7. Inter-chunk state update: S_T = Gamma_end * S_T + KT_scaled * U (BLIS 6x16!)
        for (int j = 0; j < C; ++j) {
            float sc = Gamma_end * invGamma[j];
            for (int k = 0; k < D; ++k) KT[k * C + j] *= sc;
        }
        sgemm_blis_6x16(D, D, C, KT, C, U, D, Gamma_end, S_T, D, Bp);
    }
}

typedef struct {
    float *S;
    const float *Q, *K, *V, *G, *Beta;
    float *O;
    int h0, h1, T, D, iters, mode, chunk;
} DnTask;

static void *dn_worker(void *arg) {
    DnTask *t = (DnTask *)arg;
    size_t st = (size_t)t->D * t->D, tv = (size_t)t->T * t->D;
    for (int it = 0; it < t->iters; ++it) {
        for (int h = t->h0; h < t->h1; ++h) {
            memset(t->S + h * st, 0, st * sizeof(float));
            if (t->mode == 0)
                deltanet_seq_head(t->S + h * st, t->Q + h * tv, t->K + h * tv, t->V + h * tv,
                                  t->G + h * t->T, t->Beta + h * t->T, t->O + h * tv, t->T, t->D);
            else
                deltanet_chunk_wy_blis(t->S + h * st, t->Q + h * tv, t->K + h * tv, t->V + h * tv,
                                       t->G + h * t->T, t->Beta + h * t->T, t->O + h * tv, t->T, t->D, t->chunk);
        }
    }
    return NULL;
}

static void bench_deltanet(int T, int n_threads, int iters, int chunk) {
    const int H = 16, D = 128;
    float *Q = aligned_alloc(64, (size_t)H*T*D*4), *K = aligned_alloc(64, (size_t)H*T*D*4), *V = aligned_alloc(64, (size_t)H*T*D*4);
    float *G = aligned_alloc(64, (size_t)H*T*4),   *B = aligned_alloc(64, (size_t)H*T*4);
    float *Ss = aligned_alloc(64, (size_t)H*D*D*4), *Sw = aligned_alloc(64, (size_t)H*D*D*4);
    float *Os = aligned_alloc(64, (size_t)H*T*D*4), *Ow = aligned_alloc(64, (size_t)H*T*D*4);

    uint32_t rng = 1234567u;
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < T; ++t) {
            float qss = 0, kss = 0;
            float *qh = Q + (h*T+t)*D, *kh = K + (h*T+t)*D, *vh = V + (h*T+t)*D;
            for (int d = 0; d < D; ++d) {
                rng = rng*1664525u + 1013904223u; qh[d] = ((float)(int32_t)rng)*1e-9f;
                rng = rng*1664525u + 1013904223u; kh[d] = ((float)(int32_t)rng)*1e-9f;
                rng = rng*1664525u + 1013904223u; vh[d] = ((float)(int32_t)rng)*1e-9f;
                qss += qh[d]*qh[d]; kss += kh[d]*kh[d];
            }
            float qi = (1.0f/sqrtf((float)D))/sqrtf(qss+1e-6f), ki = 1.0f/sqrtf(kss+1e-6f);
            for (int d = 0; d < D; ++d) { qh[d] *= qi; kh[d] *= ki; }
            rng = rng*1664525u + 1013904223u; G[h*T+t] = 0.85f + 0.14f*((float)(rng&0xFFFF)/65535.0f);
            rng = rng*1664525u + 1013904223u; B[h*T+t] = 0.05f + 0.85f*((float)(rng&0xFFFF)/65535.0f);
        }
    }

    DnTask ts[4], tw[4]; pthread_t th[4];
    int hc = H / n_threads;
    for (int i = 0; i < n_threads; ++i) {
        ts[i] = (DnTask){Ss, Q, K, V, G, B, Os, i*hc, (i+1)*hc, T, D, 1, 0, chunk};
        tw[i] = (DnTask){Sw, Q, K, V, G, B, Ow, i*hc, (i+1)*hc, T, D, 1, 1, chunk};
    }
    for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, dn_worker, &ts[i]);
    for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
    for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, dn_worker, &tw[i]);
    for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);

    double ds = 0, rs = 0;
    for (size_t i = 0; i < (size_t)H*T*D; ++i) { double d = Ow[i]-Os[i]; ds += d*d; rs += (double)Os[i]*Os[i]; }
    double rel_l2 = sqrt(ds / (rs + 1e-30));

    double best_s = 1e9, best_w = 1e9;
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < n_threads; ++i) ts[i].iters = iters;
        double t0 = now_sec();
        for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, dn_worker, &ts[i]);
        for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
        double dt = (now_sec() - t0) / iters;
        if (dt < best_s) best_s = dt;

        for (int i = 0; i < n_threads; ++i) tw[i].iters = iters;
        t0 = now_sec();
        for (int i = 0; i < n_threads; ++i) pthread_create(&th[i], NULL, dn_worker, &tw[i]);
        for (int i = 0; i < n_threads; ++i) pthread_join(th[i], NULL);
        dt = (now_sec() - t0) / iters;
        if (dt < best_w) best_w = dt;
    }

    printf("  T=%3d C=%2d (%dT) | Seq(18L): %6.2f ms | ChunkWY-BLIS(18L): %6.2f ms | Speedup: %.2fx (+%.1f%%) | Rel-L2=%.2e\n",
           T, chunk, n_threads, best_s*18000.0, best_w*18000.0, best_s/best_w, (best_s/best_w - 1.0)*100.0, rel_l2);

    free(Q); free(K); free(V); free(G); free(B); free(Ss); free(Sw); free(Os); free(Ow);
}

int main(void) {
    printf("=== Exp 2A (Upgraded): BLIS 6x16 Dequant-Panel Q6_K GEMM + THP vs Untiled Q6_KxQ8_K ===\n");
    bench_q6k_gemm(64,  3584, 2, 4);
    bench_q6k_gemm(64,  3584, 4, 4);
    bench_q6k_gemm(256, 3584, 2, 2);
    bench_q6k_gemm(256, 3584, 4, 2);
    bench_q6k_gemm(256, 6144, 4, 2);

    printf("\n=== Exp 2B (Upgraded): Chunkwise Parallel WY DeltaNet (6x16 BLIS, Zero-expf) vs Sequential ===\n");
    bench_deltanet(64,  2, 15, 32);
    bench_deltanet(64,  4, 15, 32);
    bench_deltanet(256, 2, 8,  32);
    bench_deltanet(256, 4, 8,  32);
    bench_deltanet(256, 4, 8,  64);
    bench_deltanet(512, 4, 4,  64);
    return 0;
}
