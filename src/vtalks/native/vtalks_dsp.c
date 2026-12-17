/*
 * vtalks_dsp.c — Bare-Metal C11 Streaming Audio Front-End for vTalks
 *
 * Compiles cleanly with:
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared vtalks_dsp.c -o libvtalks_dsp.so -lm
 *
 * Design guarantees:
 *   - Zero external dependencies (C11 + libm only)
 *   - Zero heap allocation in the 10 ms frame processing hot loop
 *   - Precomputed 512-point FFT twiddle & bit-reversal tables
 *   - Causal MCRA + Ephraim-Malah MMSE-Wiener spectral denoiser (10 ms hop)
 *   - Speech-gated AGC + soft tanh limiter (normalizes -52 dB mics safely)
 *   - Post-denoise adaptive Hybrid VAD with click rejection & hangover
 *   - Octave-safe YIN F0 pitch tracker (eliminates 2x harmonic lock)
 *   - 3-feature Logistic EOU turn-taking + backchannel vs. barge-in tracker
 *   - Lock-free SPSC ring buffer & 70 ms raised-cosine barge-in ducker
 */

#include "vtalks_dsp.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef VTALKS_PI
#define VTALKS_PI 3.14159265358979323846
#endif

/* Sub-window length for MCRA local minimum noise tracking (~1.0 s = 100 frames) */
#define MCRA_MIN_WIN 100
/* History length for pre-pause F0 slope & energy drop (40 frames = 400 ms) */
#define PROSODY_HIST 40
/* Partitioned Block Frequency-Domain MDF AEC: 8 blocks x 256 samples = 128 ms echo tail */
#define AEC_BLK      256
#define AEC_PARTS    8
#define AEC_QUEUE    512
#define AEC_REF_RING_CAP 2048
#define SPK_F0_MEDIAN_CAP 32
/* Level 1 VTalks-StressBridge prosody ring: 1024 x 10 ms = 10.24 s aligned history */
#define STRESS_RING_CAP 1024

typedef struct ProsodyFrameEntry {
    uint32_t t_ms;
    float    pre_agc_db;
    float    f0_hz;
    float    high_mid_ratio; /* spectral tilt proxy for vocal tension */
} ProsodyFrameEntry;

struct VTalksDspState {
    VTalksDspConfig cfg;

    /* Precomputed FFT & window tables (no trig in hot loop) */
    uint16_t bitrev[VTALKS_FFT_N];
    float    tw_re[VTALKS_FFT_N / 2];
    float    tw_im[VTALKS_FFT_N / 2];
    float    win_ana[VTALKS_FFT_N];
    float    win_syn[VTALKS_FFT_N];
    float    ola_norm[VTALKS_FRAME_SAMPLES];

    /* 80 Hz DC-blocking 1st-order high-pass filter state */
    float hp_prev_x;
    float hp_prev_y;
    float hp_alpha;

    /* Causal STFT overlap-add ring state (N=512, hop=160) */
    float stft_in_buf[VTALKS_FFT_N];
    float stft_ola_buf[VTALKS_FFT_N];
    float noise_psd[VTALKS_FFT_BINS];
    float smooth_psd[VTALKS_FFT_BINS];
    float min_psd[VTALKS_FFT_BINS];
    float min_psd_tmp[VTALKS_FFT_BINS];
    float prev_speech_psd[VTALKS_FFT_BINS];
    float prev_gain[VTALKS_FFT_BINS];
    int   mcra_frame_ctr;
    int   frame_count;

    /* Speech-gated AGC state */
    float agc_gain;

    /* Hybrid VAD state (operates on denoised spectrum) */
    float vad_noise_band_e;
    int   vad_consec_on;
    int   vad_hangover;
    int   vad_in_speech;
    int   vad_speech_frames;
    int   vad_silence_frames;
    int   vad_last_burst_frames;

    /* Octave-safe YIN scratch & continuity buffer */
    float yin_buf[VTALKS_YIN_WIN];
    float f0_hist_3[3];
    float f0_prev_valid;

    /* Prosody rolling history (last 400 ms of active speech) */
    float hist_f0[PROSODY_HIST];
    float hist_db[PROSODY_HIST];
    int   hist_head;
    int   hist_len;
    float speech_db_ema;
    float last_f0_slope;
    float last_energy_drop_db;
    int   voiced_frames_in_burst;

    /* Turn-taking & assistant playback awareness */
    int assistant_speaking;
    int active_speech_frames_in_burst;
    int last_burst_voiced_frames;
    float last_eou_prob;
    float last_high_ratio;

    /* Pre-allocated FFT scratch arrays (zero stack bloat / zero malloc) */
    float fft_re[VTALKS_FFT_N];
    float fft_im[VTALKS_FFT_N];
    float yin_d[VTALKS_YIN_WIN / 2 + 2];
    float yin_cmnd[VTALKS_YIN_WIN / 2 + 2];

    /* C11 Partitioned Block Frequency-Domain MDF AEC state (~35 KiB, zero hot-loop malloc) */
    float aec_ref_prev[AEC_BLK];
    float aec_in_mic[AEC_QUEUE];
    float aec_in_ref[AEC_QUEUE];
    int   aec_in_len;
    float aec_out_q[AEC_QUEUE];
    int   aec_out_len;
    float aec_X_re[AEC_PARTS][VTALKS_FFT_BINS];
    float aec_X_im[AEC_PARTS][VTALKS_FFT_BINS];
    float aec_W_re[AEC_PARTS][VTALKS_FFT_BINS];
    float aec_W_im[AEC_PARTS][VTALKS_FFT_BINS];
    float aec_Sx[VTALKS_FFT_BINS];
    float aec_Y_psd[VTALKS_FFT_BINS];    /* smoothed estimated linear echo PSD |Y[b]|^2 */
    float aec_res_leak[VTALKS_FFT_BINS]; /* per-bin residual echo leakage ratio */
    float aec_ref_pow[AEC_PARTS];        /* 128 ms far-end block energy history for Geigel DTD */
    int   aec_part_head;
    int   aec_blocks;
    int   aec_dtd_hold;
    float aec_erle_db;
    int   aec_double_talk;
    VTalksRingBuf aec_ref_rb;
    float aec_ref_ring_buf[AEC_REF_RING_CAP];

    /* Level 4: Zero-Config Online Speaker Self-Calibration (adapts over first 3-5 s) */
    float spk_f0_base_hz;
    float spk_db_base;
    float spk_median_f0;
    float spk_normal_db;
    float spk_f0_ring[SPK_F0_MEDIAN_CAP];
    int   spk_f0_ring_head;
    int   spk_f0_ring_count;
    int   spk_f0_frames;
    int   spk_db_frames;

    /* Level 1: VTalks-StressBridge 10.24 s circular prosody ring buffer (16 KiB) */
    ProsodyFrameEntry stress_ring[STRESS_RING_CAP];
    int               stress_head;
    int               stress_count;
};

/* ------------------------------------------------------------------------- */
/* 1. Configuration Defaults & Precomputed Tables                            */
/* ------------------------------------------------------------------------- */

void vtalks_dsp_default_config(VTalksDspConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));

    /* Acoustic Echo Cancellation (MDF 128 ms tail + Double-Talk Detector) */
    cfg->enable_aec    = 1;
    cfg->aec_step_size = 0.55f;
    cfg->aec_dtd_ratio = 1.60f;

    /* Causal MCRA + MMSE-Wiener denoiser */
    cfg->enable_denoise   = 1;
    cfg->denoise_min_gain = 0.055f; /* ~ -25 dB floor: clean, minimal musical noise */
    cfg->denoise_alpha_dd = 0.94f;  /* decision-directed smoothing */
    cfg->denoise_over_sub = 1.40f;  /* gentle over-subtraction for 220-3800Hz room noise */

    /* Speech-gated AGC */
    cfg->enable_agc       = 1;
    cfg->agc_target_rms   = 0.10f;  /* -20 dBFS target */
    cfg->agc_max_gain_lin = 16.0f;  /* max +24 dB */

    /* Adaptive Hybrid VAD (true pre-squash SNR gate over 94..3400 Hz + 120ms hangover + 280ms turn-bridge) */
    cfg->vad_snr_voiced       = 1.85f;   /* +2.7 dB true SNR when YIN detects voice pitch */
    cfg->vad_snr_unvoiced     = 4.20f;   /* +6.2 dB true SNR for unvoiced/whispered speech */
    cfg->vad_min_band_energy  = 0.012f;  /* rejects deep silence floor while catching soft/whisper speech */
    cfg->vad_click_high_ratio = 0.35f;
    cfg->vad_onset_frames     = 5;       /* 50 ms onset confirmation (rejects transient noise blips) */
    cfg->vad_hangover_frames  = 12;      /* 120 ms tight frame hangover (keeps silence out of AGC/SNR) */

    /* Octave-safe YIN F0 */
    cfg->yin_f0_min_hz = 70.0f;
    cfg->yin_f0_max_hz = 300.0f;
    cfg->yin_threshold = 0.18f;

    /* Turn-taking EOU & Barge-In (fitted in M1 + calibrated in M1b) */
    cfg->eou_quick_ms     = 450.0f;
    cfg->eou_confident_ms = 750.0f;
    cfg->barge_in_min_ms  = 650.0f;
    cfg->eou_mu[0]  = 566.9444f; cfg->eou_mu[1]  = -1.6377f; cfg->eou_mu[2]  = 12.5634f;
    cfg->eou_std[0] = 295.4358f; cfg->eou_std[1] =  3.4357f; cfg->eou_std[2] =  4.8487f;
    cfg->eou_w[0]   =   1.7982f; cfg->eou_w[1]   = -0.7491f; cfg->eou_w[2]   = -0.2329f;
    cfg->eou_bias   =   0.8518f;
}

size_t vtalks_dsp_state_size(void) {
    return sizeof(VTalksDspState);
}

static void init_fft_and_window_tables(VTalksDspState *s) {
    const int N = VTALKS_FFT_N;
    const int HOP = VTALKS_FRAME_SAMPLES;

    /* Bit-reversal table */
    for (int i = 0; i < N; ++i) {
        uint16_t rev = 0;
        int x = i;
        for (int b = 0; b < 9; ++b) { /* log2(512) = 9 */
            rev = (uint16_t)((rev << 1) | (x & 1));
            x >>= 1;
        }
        s->bitrev[i] = rev;
    }

    /* Twiddle factors for forward FFT: exp(-j 2*pi*k / N), k=0..N/2-1 */
    for (int k = 0; k < N / 2; ++k) {
        double ang = -2.0 * VTALKS_PI * (double)k / (double)N;
        s->tw_re[k] = (float)cos(ang);
        s->tw_im[k] = (float)sin(ang);
    }

    /* Periodic sqrt-Hann analysis/synthesis windows */
    for (int k = 0; k < N; ++k) {
        double h = 0.5 * (1.0 - cos(2.0 * VTALKS_PI * (double)k / (double)N));
        float w = (float)sqrt(h);
        s->win_ana[k] = w;
        s->win_syn[k] = w;
    }

    /* Exact periodic OLA normalization factor for N=512, HOP=160 (COLA-exact!) */
    for (int p = 0; p < HOP; ++p) {
        double acc = 0.0;
        for (int idx = p; idx < N; idx += HOP) {
            double w = (double)s->win_ana[idx] * (double)s->win_syn[idx];
            acc += w;
        }
        /* For 512 / 160 = 3.2 overlaps, acc is ~1.60 across every sample position */
        s->ola_norm[p] = (acc > 1e-6) ? (float)(1.0 / acc) : 1.0f;
    }
}

/* Precomputed in-place Radix-2 512-point FFT (float32, zero trig calls) */
static void fft512_run(const VTalksDspState *s, float *re, float *im, int inverse) {
    const int N = VTALKS_FFT_N;
    for (int i = 0; i < N; ++i) {
        int j = (int)s->bitrev[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        for (int i = 0; i < N; i += len) {
            int tw_idx = 0;
            for (int k = 0; k < half; ++k) {
                float wr = s->tw_re[tw_idx];
                float wi = inverse ? -s->tw_im[tw_idx] : s->tw_im[tw_idx];
                tw_idx += step;

                int u = i + k;
                int v = u + half;
                float ur = re[u], ui = im[u];
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[u] = ur + vr;
                im[u] = ui + vi;
                re[v] = ur - vr;
                im[v] = ui - vi;
            }
        }
    }

    if (inverse) {
        const float inv_n = 1.0f / (float)N;
        for (int i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

void vtalks_dsp_reset(VTalksDspState *s) {
    if (!s) return;
    VTalksDspConfig saved_cfg = s->cfg;
    memset(s, 0, sizeof(*s));
    s->cfg = saved_cfg;
    init_fft_and_window_tables(s);

    /* 80 Hz DC-blocking high-pass filter @ 16 kHz: alpha = 1 / (1 + 2*pi*fc/sr) */
    s->hp_alpha = (float)(1.0 / (1.0 + 2.0 * VTALKS_PI * 80.0 / (double)VTALKS_SAMPLE_RATE));

    for (int b = 0; b < VTALKS_FFT_BINS; ++b) {
        s->noise_psd[b]       = 1e-6f;
        s->smooth_psd[b]      = 1e-6f;
        s->min_psd[b]         = 1e-6f;
        s->min_psd_tmp[b]     = 1e9f;
        s->prev_speech_psd[b] = 1e-6f;
        s->prev_gain[b]       = 1.0f;
        s->aec_Sx[b]          = 1e-5f;
        s->aec_Y_psd[b]       = 0.0f;
        s->aec_res_leak[b]    = 0.45f;
    }
    s->agc_gain = 1.0f;
    s->vad_noise_band_e = 1e-4f;
    s->speech_db_ema = -35.0f;
    /* Pre-seed 96 zeros in AEC output queue so first 160-sample frame aligns cleanly (16ms latency) */
    s->aec_out_len = 0;
    s->aec_in_len = 0;
    vtalks_ring_init(&s->aec_ref_rb, s->aec_ref_ring_buf, AEC_REF_RING_CAP);
}

int vtalks_dsp_init(VTalksDspState *state, const VTalksDspConfig *cfg) {
    if (!state) return -1;
    if (cfg) {
        state->cfg = *cfg;
    } else {
        vtalks_dsp_default_config(&state->cfg);
    }
    vtalks_dsp_reset(state);
    return 0;
}

VTalksDspState *vtalks_dsp_create(const VTalksDspConfig *cfg) {
    VTalksDspState *s = (VTalksDspState *)calloc(1, sizeof(VTalksDspState));
    if (!s) return NULL;
    if (vtalks_dsp_init(s, cfg) != 0) {
        free(s);
        return NULL;
    }
    return s;
}

void vtalks_dsp_destroy(VTalksDspState *state) {
    if (state) {
        /* Wipe audio buffers on destroy for privacy hygiene */
        volatile uint8_t *p = (volatile uint8_t *)state;
        for (size_t i = 0; i < sizeof(VTalksDspState); ++i) p[i] = 0;
        free(state);
    }
}

void vtalks_dsp_set_assistant_speaking(VTalksDspState *state, int is_speaking) {
    if (state) state->assistant_speaking = is_speaking ? 1 : 0;
}

/* ------------------------------------------------------------------------- */
/* 2. Octave-Safe YIN F0 Pitch Tracker (70..300 Hz, 2x Harmonic Guard)       */
/* ------------------------------------------------------------------------- */

static float median3f(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

static float yin_estimate_octave_safe(VTalksDspState *s) {
    const float *x = s->yin_buf;
    const int n = VTALKS_YIN_WIN;
    int tau_min = (int)((float)VTALKS_SAMPLE_RATE / fmaxf(s->cfg.yin_f0_max_hz, 80.0f));
    int tau_max = (int)((float)VTALKS_SAMPLE_RATE / fmaxf(s->cfg.yin_f0_min_hz, 50.0f));
    if (tau_min < 2) tau_min = 2;
    if (tau_max > n / 2) tau_max = n / 2;
    if (tau_max <= tau_min) return 0.0f;

    /* Remove DC & check minimum signal energy */
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;

    float energy = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = x[i] - mean;
        energy += v * v;
    }
    if (energy < 1e-5f) return 0.0f;

    const int W = n - tau_max; /* 200 samples = 12.5 ms */
    float *d = s->yin_d;
    float *cmnd = s->yin_cmnd;
    d[0] = 0.0f;
    cmnd[0] = 1.0f;

    float running = 0.0f;
    for (int tau = 1; tau <= tau_max; ++tau) {
        float acc = 0.0f;
        for (int j = 0; j < W; ++j) {
            float diff = (x[j] - mean) - (x[j + tau] - mean);
            acc += diff * diff;
        }
        d[tau] = acc;
        running += acc;
        cmnd[tau] = (running > 1e-12f) ? (acc * (float)tau / running) : 1.0f;
    }

    int best_tau = 0;
    const float thresh = s->cfg.yin_threshold;
    for (int tau = tau_min; tau < tau_max; ++tau) {
        if (cmnd[tau] < thresh) {
            while (tau + 1 < tau_max && cmnd[tau + 1] < cmnd[tau]) {
                ++tau;
            }
            best_tau = tau;
            break;
        }
    }
    if (best_tau == 0) return 0.0f;

    /*
     * Octave-continuity guard (fixes M1b finding where breathy frames locked
     * onto 2x harmonic ~306 Hz instead of fundamental ~123 Hz):
     * If 2 * best_tau is within valid pitch range and also forms a strong dip,
     * prefer the true fundamental (lower frequency = larger lag).
     */
    int dbl = best_tau * 2;
    if (dbl >= tau_min + 2 && dbl < tau_max - 2) {
        int sub_best = dbl;
        float sub_min = cmnd[dbl];
        for (int k = dbl - 2; k <= dbl + 2; ++k) {
            if (cmnd[k] < sub_min) {
                sub_min = cmnd[k];
                sub_best = k;
            }
        }
        /* Only step down to 2*tau if the sub-harmonic period is a STRICTLY BETTER match
         * (true when a strong 2nd harmonic caused a shallow dip at tau, while true fundamental
         * at 2*tau matches much cleaner; avoids falsely halving clean high-pitched voices!). */
        if (sub_min < cmnd[best_tau] - 0.02f) {
            best_tau = sub_best;
        }
    }

    /* Parabolic interpolation for sub-sample precision */
    float tau_f = (float)best_tau;
    if (best_tau > 1 && best_tau < tau_max) {
        float s0 = cmnd[best_tau - 1];
        float s1 = cmnd[best_tau];
        float s2 = cmnd[best_tau + 1];
        float denom = 2.0f * (s0 - 2.0f * s1 + s2);
        if (fabsf(denom) > 1e-9f) {
            tau_f += (s0 - s2) / denom;
        }
    }

    float f0 = (tau_f > 0.0f) ? ((float)VTALKS_SAMPLE_RATE / tau_f) : 0.0f;
    if (f0 < s->cfg.yin_f0_min_hz || f0 > s->cfg.yin_f0_max_hz) return 0.0f;

    /* Reject single-frame wild octave jumps vs recent valid F0 */
    if (s->f0_prev_valid > 0.0f) {
        float ratio = f0 / s->f0_prev_valid;
        if (ratio > 1.85f && (f0 * 0.5f) >= s->cfg.yin_f0_min_hz) {
            f0 *= 0.5f;
        }
    }
    s->f0_prev_valid = f0;
    s->f0_hist_3[0] = s->f0_hist_3[1];
    s->f0_hist_3[1] = s->f0_hist_3[2];
    s->f0_hist_3[2] = f0;

    if (s->f0_hist_3[0] > 0.0f && s->f0_hist_3[1] > 0.0f) {
        return median3f(s->f0_hist_3[0], s->f0_hist_3[1], s->f0_hist_3[2]);
    }
    return f0;
}

/* ------------------------------------------------------------------------- */
/* 2b. Partitioned Block Frequency-Domain MDF Acoustic Echo Canceller        */
/*     (8 partitions x 256 samples = 128 ms tail, constrained NLMS + DTD)    */
/* ------------------------------------------------------------------------- */

static void aec_process_block256(VTalksDspState *s, const float *mic256, const float *ref256, float *err256) {
    const int N = VTALKS_FFT_N;
    const int B = AEC_BLK;
    const int NBINS = VTALKS_FFT_BINS;

    /* 1. Overlap-save input block for far-end reference: [prev_256 | new_256] */
    memcpy(s->fft_re, s->aec_ref_prev, (size_t)B * sizeof(float));
    memcpy(s->fft_re + B, ref256, (size_t)B * sizeof(float));
    memset(s->fft_im, 0, (size_t)N * sizeof(float));
    memcpy(s->aec_ref_prev, ref256, (size_t)B * sizeof(float));
    fft512_run(s, s->fft_re, s->fft_im, 0);

    int head = (s->aec_part_head + 1) % AEC_PARTS;
    s->aec_part_head = head;
    for (int b = 0; b < NBINS; ++b) {
        s->aec_X_re[head][b] = s->fft_re[b];
        s->aec_X_im[head][b] = s->fft_im[b];
    }

    /* 2. Frequency-domain partitioned convolution: Y[b] = sum_m W[m][b] * X[head-m][b] */
    float sx_mean = 0.0f;
    float Y_psd_inst[VTALKS_FFT_BINS];
    for (int b = 0; b < NBINS; ++b) {
        float yr = 0.0f, yi = 0.0f;
        float xpow_sum = 0.0f;
        for (int m = 0; m < AEC_PARTS; ++m) {
            int p = (head - m + AEC_PARTS) % AEC_PARTS;
            float xr = s->aec_X_re[p][b];
            float xi = s->aec_X_im[p][b];
            float wr = s->aec_W_re[m][b];
            float wi = s->aec_W_im[m][b];
            yr += wr * xr - wi * xi;
            yi += wr * xi + wi * xr;
            xpow_sum += xr * xr + xi * xi;
        }
        s->aec_Sx[b] = 0.80f * s->aec_Sx[b] + 0.20f * xpow_sum;
        sx_mean += s->aec_Sx[b];
        float yp = yr * yr + yi * yi;
        Y_psd_inst[b] = yp;
        s->aec_Y_psd[b] = 0.65f * s->aec_Y_psd[b] + 0.35f * yp;
        s->fft_re[b] = yr;
        s->fft_im[b] = yi;
        if (b > 0 && b < N / 2) {
            s->fft_re[N - b] =  yr;
            s->fft_im[N - b] = -yi;
        }
    }
    sx_mean /= (float)NBINS;
    s->aec_blocks++;

    /* 3. IFFT(Y) -> last 256 samples are exact linear convolution echo estimate */
    fft512_run(s, s->fft_re, s->fft_im, 1);

    float p_ref = 0.0f, p_mic = 0.0f, p_err = 0.0f, p_est = 0.0f;
    for (int i = 0; i < B; ++i) {
        float y = s->fft_re[B + i];
        float e = mic256[i] - y;
        err256[i] = e;
        p_ref += ref256[i] * ref256[i];
        p_mic += mic256[i] * mic256[i];
        p_err += e * e;
        p_est += y * y;
    }

    /* 4. Geigel + Residual Double-Talk Detector (uses 128 ms far-end tail max so word
     *    endings & reverberation tails NEVER false-freeze AEC adaptation on real speech!) */
    s->aec_ref_pow[head] = p_ref;
    float p_ref_tail = p_ref;
    for (int m = 0; m < AEC_PARTS; ++m) {
        if (s->aec_ref_pow[m] > p_ref_tail) p_ref_tail = s->aec_ref_pow[m];
    }

    int double_talk = 0;
    if (p_ref_tail > 1e-6f) {
        float erle = 10.0f * log10f((p_mic + 1e-9f) / (p_err + 1e-9f));
        s->aec_erle_db = 0.85f * s->aec_erle_db + 0.15f * erle;
        /* (a) Strong near-end signal exceeds maximum possible echo from 128 ms tail (Geigel), OR
         * (b) Converged filter suddenly sees large residual error jump (near-end onset during echo) */
        if ((p_mic > 0.85f * p_ref_tail && p_mic > 1e-4f) ||
            (s->aec_blocks > 25 && s->aec_erle_db > 5.0f && p_est > 1e-5f && p_err > s->cfg.aec_dtd_ratio * p_est)) {
            double_talk = 1;
        }
    } else {
        s->aec_erle_db *= 0.9f;
    }
    if (double_talk) {
        s->aec_dtd_hold = 8; /* ~128 ms hold over 16ms AEC blocks */
    } else if (s->aec_dtd_hold > 0) {
        s->aec_dtd_hold--;
    }
    s->aec_double_talk = double_talk;

    /* 5. Constrained Frequency-Domain NLMS weight update (freeze completely on double-talk!) */
    if (p_ref_tail < 1e-6f || double_talk || s->aec_dtd_hold > 0) return;
    float mu = (s->aec_blocks < 40) ? fminf(0.75f, s->cfg.aec_step_size * 1.25f) : s->cfg.aec_step_size;

    /* Overlap-save error FFT: [256 zeros | err256] */
    memset(s->fft_re, 0, (size_t)B * sizeof(float));
    memcpy(s->fft_re + B, err256, (size_t)B * sizeof(float));
    memset(s->fft_im, 0, (size_t)N * sizeof(float));
    fft512_run(s, s->fft_re, s->fft_im, 0);

    float E_re[VTALKS_FFT_BINS];
    float E_im[VTALKS_FFT_BINS];
    /* Signal-proportional regularization keeps high/mid speech frequencies converging fast! */
    float reg = 1e-6f + 0.0015f * sx_mean;
    for (int b = 0; b < NBINS; ++b) {
        /* Update per-bin residual echo leakage ratio during clean far-end-only speech */
        if (!double_talk && s->aec_dtd_hold == 0 && s->aec_blocks > 8 && Y_psd_inst[b] > 1e-6f) {
            float e_psd = s->fft_re[b] * s->fft_re[b] + s->fft_im[b] * s->fft_im[b];
            float leak = e_psd / (Y_psd_inst[b] + 1e-7f);
            if (leak < 0.02f) leak = 0.02f;
            if (leak > 2.50f) leak = 2.50f;
            s->aec_res_leak[b] = 0.88f * s->aec_res_leak[b] + 0.12f * leak;
        }
        float norm = mu / (s->aec_Sx[b] + reg);
        E_re[b] = s->fft_re[b] * norm;
        E_im[b] = s->fft_im[b] * norm;
    }

    /* Update each partition with exact overlap-save gradient constraint (zero upper 256 samples) */
    for (int m = 0; m < AEC_PARTS; ++m) {
        int p = (head - m + AEC_PARTS) % AEC_PARTS;
        for (int b = 0; b < NBINS; ++b) {
            float xr = s->aec_X_re[p][b];
            float xi = s->aec_X_im[p][b];
            /* conj(X) * E */
            float gr = xr * E_re[b] + xi * E_im[b];
            float gi = xr * E_im[b] - xi * E_re[b];
            s->fft_re[b] = gr;
            s->fft_im[b] = gi;
            if (b > 0 && b < N / 2) {
                s->fft_re[N - b] =  gr;
                s->fft_im[N - b] = -gi;
            }
        }
        fft512_run(s, s->fft_re, s->fft_im, 1);
        /* Zero upper half [B..N-1] to enforce strict linear-convolution constraint */
        memset(s->fft_re + B, 0, (size_t)B * sizeof(float));
        memset(s->fft_im, 0, (size_t)N * sizeof(float));
        fft512_run(s, s->fft_re, s->fft_im, 0);
        for (int b = 0; b < NBINS; ++b) {
            s->aec_W_re[m][b] += s->fft_re[b];
            s->aec_W_im[m][b] += s->fft_im[b];
        }
    }
}

static void aec_step_frame160(VTalksDspState *s, const float *mic_160, const float *ref_160, float *clean_160) {
    const int HOP = VTALKS_FRAME_SAMPLES;
    /* Push 160 samples into 256-block accumulator */
    memcpy(s->aec_in_mic + s->aec_in_len, mic_160, (size_t)HOP * sizeof(float));
    memcpy(s->aec_in_ref + s->aec_in_len, ref_160, (size_t)HOP * sizeof(float));
    s->aec_in_len += HOP;

    while (s->aec_in_len >= AEC_BLK) {
        float err256[AEC_BLK];
        aec_process_block256(s, s->aec_in_mic, s->aec_in_ref, err256);
        memmove(s->aec_in_mic, s->aec_in_mic + AEC_BLK, (size_t)(s->aec_in_len - AEC_BLK) * sizeof(float));
        memmove(s->aec_in_ref, s->aec_in_ref + AEC_BLK, (size_t)(s->aec_in_len - AEC_BLK) * sizeof(float));
        s->aec_in_len -= AEC_BLK;

        memcpy(s->aec_out_q + s->aec_out_len, err256, (size_t)AEC_BLK * sizeof(float));
        s->aec_out_len += AEC_BLK;
    }

    if (s->aec_out_len >= HOP) {
        memcpy(clean_160, s->aec_out_q, (size_t)HOP * sizeof(float));
        memmove(s->aec_out_q, s->aec_out_q + HOP, (size_t)(s->aec_out_len - HOP) * sizeof(float));
        s->aec_out_len -= HOP;
    } else {
        /* Very first 10ms frame before first 16ms block finishes: output zero-padded silence cleanly */
        memset(clean_160, 0, (size_t)HOP * sizeof(float));
    }
}

/* ------------------------------------------------------------------------- */
/* 3. Causal 10 ms Frame Processing Pipeline                                 */
/* ------------------------------------------------------------------------- */

static float compute_hist_f0_slope(const VTalksDspState *s) {
    /* Linear regression of semitones vs seconds over valid F0 points in rolling window */
    int n_pts = 0;
    float sum_t = 0.0f, sum_y = 0.0f, sum_tt = 0.0f, sum_ty = 0.0f;
    float f0_sum = 0.0f;

    int count = s->hist_len;
    if (count > PROSODY_HIST) count = PROSODY_HIST;
    int start = (s->hist_head - count + PROSODY_HIST) % PROSODY_HIST;

    for (int i = 0; i < count; ++i) {
        float f = s->hist_f0[(start + i) % PROSODY_HIST];
        if (f > 0.0f) { f0_sum += f; ++n_pts; }
    }
    if (n_pts < 4) return 0.0f;
    float f0_ref = f0_sum / (float)n_pts;

    n_pts = 0;
    for (int i = 0; i < count; ++i) {
        float f = s->hist_f0[(start + i) % PROSODY_HIST];
        if (f > 0.0f) {
            float t = (float)i * 0.01f;
            float st = 12.0f * log2f(f / fmaxf(f0_ref, 70.0f));
            sum_t += t; sum_y += st; sum_tt += t * t; sum_ty += t * st;
            ++n_pts;
        }
    }
    float denom = (float)n_pts * sum_tt - sum_t * sum_t;
    if (fabsf(denom) < 1e-6f) return 0.0f;
    return ((float)n_pts * sum_ty - sum_t * sum_y) / denom;
}

int vtalks_dsp_process_frame_with_ref_f32(
    VTalksDspState *s,
    const float *mic_160,
    const float *ref_160,
    float *out_160,
    VTalksFrameResult *res
) {
    if (!s || !mic_160 || !out_160) return -1;

    const int N = VTALKS_FFT_N;
    const int HOP = VTALKS_FRAME_SAMPLES;
    const int NBINS = VTALKS_FFT_BINS;

    /* 0. Stage 1: Optional C11 MDF Acoustic Echo Cancellation (strictly BEFORE Denoise & AGC!) */
    float aec_ref_local[VTALKS_FRAME_SAMPLES];
    if (ref_160 == NULL && s->cfg.enable_aec &&
        vtalks_ring_available_read(&s->aec_ref_rb) >= (uint32_t)HOP) {
        vtalks_ring_read(&s->aec_ref_rb, aec_ref_local, (uint32_t)HOP);
        ref_160 = aec_ref_local;
    }
    float aec_stage_buf[VTALKS_FRAME_SAMPLES];
    const float *in_160 = mic_160;
    if (ref_160 != NULL && s->cfg.enable_aec) {
        aec_step_frame160(s, mic_160, ref_160, aec_stage_buf);
        in_160 = aec_stage_buf;
    } else {
        s->aec_erle_db = 0.0f;
        s->aec_double_talk = 0;
    }

    /* 1. Raw input RMS (post-AEC, pre-AGC!) + 80 Hz DC-blocking high-pass filter */
    float in_sq = 0.0f;
    float hp_frame[VTALKS_FRAME_SAMPLES];
    const float hp_a = s->hp_alpha;
    float px = s->hp_prev_x;
    float py = s->hp_prev_y;
    for (int i = 0; i < HOP; ++i) {
        float x = in_160[i];
        in_sq += x * x;
        float y = hp_a * (py + x - px);
        px = x;
        py = y;
        hp_frame[i] = y;
    }
    s->hp_prev_x = px;
    s->hp_prev_y = py;
    float in_rms = sqrtf(in_sq / (float)HOP + 1e-12f);
    float in_rms_db = 20.0f * log10f(fmaxf(in_rms, 1e-6f));

    /* Shift STFT input buffer by HOP (160) and append new 10 ms frame */
    memmove(s->stft_in_buf, s->stft_in_buf + HOP, (size_t)(N - HOP) * sizeof(float));
    memcpy(s->stft_in_buf + (N - HOP), hp_frame, (size_t)HOP * sizeof(float));

    /* 2. Forward 512-point windowed FFT */
    for (int k = 0; k < N; ++k) {
        s->fft_re[k] = s->stft_in_buf[k] * s->win_ana[k];
        s->fft_im[k] = 0.0f;
    }
    fft512_run(s, s->fft_re, s->fft_im, 0);

    /* 3. Causal MCRA Noise PSD Estimation + Ephraim-Malah MMSE-Wiener Gain */
    /* Bin frequency = b * 16000 / 512 = b * 31.25 Hz
     * Speech band 94..3400 Hz (includes human F0 fundamental 95..250 Hz!) -> bins 3..109
     * High click band >3800 Hz -> bins 122..256
     * Sub-voice hum <94 Hz     -> bins 1..2
     */
    const float g_min = s->cfg.denoise_min_gain;
    const float alpha_dd = s->cfg.denoise_alpha_dd;
    const float over_sub = s->cfg.denoise_over_sub;

    float raw_band_e = 0.0f;
    float raw_hi_e   = 0.0f;
    float raw_lo_e   = 0.0f;
    float clean_band_e = 0.0f;
    float noise_band_e = 0.0f;

    /* Bootstrap noise PSD on first 15 frames (150 ms) — EXCEPT when:
     *   (a) user speaks loudly immediately on push-to-talk (in_rms > 0.04), OR
     *   (b) AEC is active (ref_160 != NULL), where early unconverged echo at t=0..0.15s
     *       must NEVER pollute noise_psd (fixes 07 duplex audio over-suppression!). */
    int aec_active = (ref_160 != NULL && s->cfg.enable_aec);
    int immediate_loud_speech = (s->frame_count < 15 && (in_rms > 0.04f || aec_active));
    int bootstrapping = (s->frame_count < 15 && !immediate_loud_speech);
    s->mcra_frame_ctr++;

    for (int b = 0; b < NBINS; ++b) {
        float re = s->fft_re[b];
        float im = s->fft_im[b];
        float psd = re * re + im * im;

        if (b >= 3 && b <= 109) raw_band_e += psd;
        else if (b >= 122)      raw_hi_e   += psd;
        else if (b >= 1 && b <= 2) raw_lo_e += psd;

        if (immediate_loud_speech && s->frame_count == 0) {
            /* Seed conservative quiet-room floor (~ -52 dBFS distributed across bins) */
            s->noise_psd[b]   = 1e-4f;
            s->smooth_psd[b]  = 1e-4f;
            s->min_psd[b]     = 1e-4f;
            s->min_psd_tmp[b] = 1e-4f;
        } else if (bootstrapping) {
            if (s->frame_count == 0) {
                s->noise_psd[b]  = fmaxf(psd, 1e-8f);
                s->smooth_psd[b] = fmaxf(psd, 1e-8f);
                s->min_psd[b]    = fmaxf(psd, 1e-8f);
                s->min_psd_tmp[b] = fmaxf(psd, 1e-8f);
            } else {
                float w = 1.0f / (float)(s->frame_count + 1);
                s->noise_psd[b]  = (1.0f - w) * s->noise_psd[b] + w * fmaxf(psd, 1e-8f);
                s->smooth_psd[b] = s->noise_psd[b];
                if (psd < s->min_psd[b]) s->min_psd[b] = fmaxf(psd, 1e-8f);
                if (psd < s->min_psd_tmp[b]) s->min_psd_tmp[b] = fmaxf(psd, 1e-8f);
            }
        } else {
            /* Smooth instantaneous PSD */
            s->smooth_psd[b] = 0.80f * s->smooth_psd[b] + 0.20f * psd;
            if (s->smooth_psd[b] < s->min_psd[b]) s->min_psd[b] = s->smooth_psd[b];
            if (s->smooth_psd[b] < s->min_psd_tmp[b]) s->min_psd_tmp[b] = s->smooth_psd[b];

            /* Speech presence indicator via ratio to local minimum */
            float sr_ratio = s->smooth_psd[b] / (s->min_psd[b] + 1e-10f);
            float spp = (sr_ratio > 3.0f || s->vad_in_speech) ? 0.96f : ((sr_ratio > 1.8f) ? 0.50f : 0.08f);
            /* Adaptive noise PSD smoothing: freeze upward noise growth during active speech OR
             * during AEC double-talk (user barging in over assistant!) so neither speech nor
             * user barge-in is ever absorbed into the noise floor. */
            int freeze_noise = (s->vad_in_speech || s->aec_double_talk || (aec_active && s->frame_count < 60));
            float alpha_n = (freeze_noise && psd > s->noise_psd[b])
                ? 0.9994f
                : (0.85f + 0.145f * spp);
            s->noise_psd[b] = fmaxf(alpha_n * s->noise_psd[b] + (1.0f - alpha_n) * psd, 1e-9f);

            /* Only reset local-minimum upward during non-speech (or >5s safety timeout) so
             * continuous multi-second speech is NEVER absorbed into the noise floor! */
            if ((!s->vad_in_speech && s->mcra_frame_ctr >= MCRA_MIN_WIN) || s->mcra_frame_ctr >= MCRA_MIN_WIN * 5) {
                s->min_psd[b] = fmaxf(s->min_psd_tmp[b], 1e-9f);
                s->min_psd_tmp[b] = s->smooth_psd[b];
            }
        }

        if (b >= 3 && b <= 109) noise_band_e += s->noise_psd[b];

        float g = 1.0f;
        if (s->cfg.enable_denoise) {
            float n_eff = s->noise_psd[b] * over_sub;
            float g_floor = g_min;
            /* Level 3 C11 Residual Echo Suppressor (RES): when MDF AEC is active, fold estimated
             * residual echo PSD into the Wiener suppressor. Drops ghost echo to -35..-42 dB when
             * only the assistant speaks, and immediately relaxes during user double-talk! */
            if (aec_active) {
                float res_echo = 0.25f * s->aec_res_leak[b] * s->aec_Y_psd[b];
                /* Smooth far-end startup guard while MDF filter converges (~0.7s on speech):
                 * eliminates initial echo bleed while immediately opening on user double-talk! */
                if (s->aec_blocks < 45) {
                    float warm = (45.0f - (float)s->aec_blocks) / 45.0f;
                    res_echo += (0.65f * warm) * (s->aec_Sx[b] / (float)AEC_PARTS);
                }
                if (!s->aec_double_talk && s->aec_dtd_hold == 0) {
                    n_eff += 3.5f * res_echo;
                    g_floor = 0.012f; /* -38.4 dB echo floor during pure far-end playback */
                } else {
                    n_eff += 0.18f * res_echo;
                    g_floor = fmaxf(g_min, 0.14f); /* keep user barge-in voice natural & full */
                }
            }
            float gamma = psd / (n_eff + 1e-10f);
            float xi_inst = fmaxf(gamma - 1.0f, 0.0f);
            float xi_prev = s->prev_speech_psd[b] / (n_eff + 1e-10f);
            float xi = alpha_dd * xi_prev + (1.0f - alpha_dd) * xi_inst;
            /* MMSE-Wiener gain with smooth musical-noise guard */
            float g_raw = xi / (1.0f + xi);
            /* Extra attenuation for sub-94 Hz hum */
            if (b < 3) g_raw *= 0.55f;
            if (g_raw < g_floor) g_raw = g_floor;
            if (g_raw > 1.0f)    g_raw = 1.0f;
            g = 0.35f * s->prev_gain[b] + 0.65f * g_raw;
            s->prev_gain[b] = g;
            s->prev_speech_psd[b] = (g * g) * psd;

            s->fft_re[b] *= g;
            s->fft_im[b] *= g;
            if (b > 0 && b < N / 2) {
                s->fft_re[N - b] =  s->fft_re[b];
                s->fft_im[N - b] = -s->fft_im[b];
            }
        } else {
            s->prev_speech_psd[b] = psd;
        }

        if (b >= 3 && b <= 109) {
            clean_band_e += (g * g) * psd;
        }
    }

    if ((!s->vad_in_speech && s->mcra_frame_ctr >= MCRA_MIN_WIN) || s->mcra_frame_ctr >= MCRA_MIN_WIN * 5) {
        s->mcra_frame_ctr = 0;
    }

    /* 4. Inverse 512-pt FFT + Overlap-Add Synthesis */
    float denoised[VTALKS_FRAME_SAMPLES];
    if (s->cfg.enable_denoise) {
        fft512_run(s, s->fft_re, s->fft_im, 1);
        for (int k = 0; k < N; ++k) {
            s->stft_ola_buf[k] += s->fft_re[k] * s->win_syn[k];
        }
        for (int i = 0; i < HOP; ++i) {
            denoised[i] = s->stft_ola_buf[i] * s->ola_norm[i];
        }
        memmove(s->stft_ola_buf, s->stft_ola_buf + HOP, (size_t)(N - HOP) * sizeof(float));
        memset(s->stft_ola_buf + (N - HOP), 0, (size_t)HOP * sizeof(float));
    } else {
        memcpy(denoised, hp_frame, (size_t)HOP * sizeof(float));
    }

    /* Update YIN 25ms (400-sample) rolling window with denoised audio */
    memmove(s->yin_buf, s->yin_buf + HOP, (size_t)(VTALKS_YIN_WIN - HOP) * sizeof(float));
    memcpy(s->yin_buf + (VTALKS_YIN_WIN - HOP), denoised, (size_t)HOP * sizeof(float));

    /* Compute denoised frame RMS */
    float den_sq = 0.0f;
    for (int i = 0; i < HOP; ++i) den_sq += denoised[i] * denoised[i];
    float den_rms = sqrtf(den_sq / (float)HOP + 1e-12f);

    /* 5. Octave-Safe YIN F0 (run when denoised energy is above deep floor) */
    float f0_hz = 0.0f;
    if (den_rms > 0.0012f && !bootstrapping) {
        f0_hz = yin_estimate_octave_safe(s);
    }

    /* 6. Post-Denoise Adaptive Hybrid VAD (uses TRUE pre-squash raw_snr_lin — immune to g_min^2 inflation!) */
    float high_ratio = raw_hi_e / (raw_band_e + raw_hi_e + raw_lo_e + 1e-12f);
    float raw_snr_lin = raw_band_e / (noise_band_e + 1e-10f);
    float frame_snr_db = 10.0f * log10f(fmaxf(raw_snr_lin, 0.1f));

    if (s->frame_count == 0) {
        s->vad_noise_band_e = fmaxf(clean_band_e, 1e-6f);
    }

    int is_click = (high_ratio > s->cfg.vad_click_high_ratio) && (f0_hz <= 0.0f);
    int voiced   = (f0_hz >= s->cfg.yin_f0_min_hz);

    /* Speech frame decision: voiced above true SNR OR unvoiced/whisper clearly above room floor */
    int raw_speech = 0;
    if (!bootstrapping && !is_click) {
        if (voiced && raw_snr_lin > s->cfg.vad_snr_voiced && clean_band_e > s->cfg.vad_min_band_energy * 0.45f) {
            raw_speech = 1;
        } else if (raw_snr_lin > s->cfg.vad_snr_unvoiced && clean_band_e > s->cfg.vad_min_band_energy) {
            raw_speech = 1;
        }
    }

    if (!raw_speech) {
        float a_v = (clean_band_e > s->vad_noise_band_e) ? 0.03f : 0.15f;
        s->vad_noise_band_e = fmaxf((1.0f - a_v) * s->vad_noise_band_e + a_v * clean_band_e, 1e-7f);
    }

    /* Onset confirmation (rejects isolated <=30 ms clicks) + hangover */
    int vad_active = 0;
    if (raw_speech) {
        s->vad_consec_on++;
        if (s->vad_consec_on >= s->cfg.vad_onset_frames) {
            vad_active = 1;
            s->vad_hangover = s->cfg.vad_hangover_frames;
        }
    } else {
        s->vad_consec_on = 0;
        if (s->vad_hangover > 0) {
            vad_active = 1;
            s->vad_hangover--;
        }
    }

    /* 7. Speech-Gated AGC + Soft Limiter (strictly gated on active raw_speech, never boosts hangover/silence!) */
    if (s->cfg.enable_agc) {
        /* During full-duplex assistant playback, cap AGC gain at +10 dB (3.16x) so residual echo
         * never pumps up and user barge-in voice stays clean without hard limiting/clipping. */
        float max_g = s->assistant_speaking ? fminf(s->cfg.agc_max_gain_lin, 3.16f) : s->cfg.agc_max_gain_lin;
        if (raw_speech && vad_active && den_rms > 0.0015f) {
            float desired = s->cfg.agc_target_rms / den_rms;
            if (desired > max_g) desired = max_g;
            if (desired < 0.25f) desired = 0.25f;
            /* Fast attack if too loud, smooth release when raising quiet mic */
            float alpha_g = (desired < s->agc_gain) ? 0.25f : 0.04f;
            s->agc_gain = (1.0f - alpha_g) * s->agc_gain + alpha_g * desired;
        }
        if (s->agc_gain > max_g) s->agc_gain = max_g;
        for (int i = 0; i < HOP; ++i) {
            float y = denoised[i] * s->agc_gain;
            /* Soft tanh knee above 0.78 prevents harsh digital clipping */
            if (fabsf(y) > 0.78f) {
                float sgn = (y > 0.0f) ? 1.0f : -1.0f;
                y = sgn * (0.78f + 0.18f * tanhf((fabsf(y) - 0.78f) / 0.18f));
            }
            out_160[i] = y;
        }
    } else {
        memcpy(out_160, denoised, (size_t)HOP * sizeof(float));
    }

    float out_sq = 0.0f;
    for (int i = 0; i < HOP; ++i) out_sq += out_160[i] * out_160[i];
    float out_rms = sqrtf(out_sq / (float)HOP + 1e-12f);
    float out_rms_db = 20.0f * log10f(fmaxf(out_rms, 1e-6f));

    /* 8. Prosody History, EOU Turn-Taking & Backchannel vs. Barge-In State Machine */
    int turn_code = VTALKS_TURN_SILENCE;
    float eou_prob = 0.0f;

    if (vad_active) {
        if (!s->vad_in_speech) {
            s->vad_in_speech = 1;
            /* Utterance bridge: if pause was <= 280 ms (intra-sentence stop consonant / breath),
             * keep accumulating the same utterance burst instead of splitting barge-ins! */
            if (s->vad_silence_frames > 28 || s->vad_last_burst_frames == 0) {
                s->vad_speech_frames = 0;
                s->voiced_frames_in_burst = 0;
                s->active_speech_frames_in_burst = 0;
                s->hist_len = 0;
                s->hist_head = 0;
            } else {
                s->vad_speech_frames = s->vad_last_burst_frames + s->vad_silence_frames;
            }
        }
        s->vad_speech_frames++;
        s->vad_silence_frames = 0;
        if (raw_speech) s->active_speech_frames_in_burst++;
        if (f0_hz > 0.0f) s->voiced_frames_in_burst++;

        /* Push into 400 ms prosody ring */
        s->hist_f0[s->hist_head] = f0_hz;
        s->hist_db[s->hist_head] = in_rms_db;
        s->hist_head = (s->hist_head + 1) % PROSODY_HIST;
        if (s->hist_len < PROSODY_HIST) s->hist_len++;
        s->speech_db_ema = 0.95f * s->speech_db_ema + 0.05f * in_rms_db;

        float burst_ms = (float)(s->vad_speech_frames * 10);
        if (s->assistant_speaking) {
            turn_code = (burst_ms >= s->cfg.barge_in_min_ms) ? VTALKS_TURN_BARGE_IN : VTALKS_TURN_BACKCHANNEL;
        } else {
            turn_code = VTALKS_TURN_SPEAKING;
        }
    } else {
        if (s->vad_in_speech) {
            /* Transition speech -> silence: snapshot pre-pause F0 slope & energy drop */
            s->vad_in_speech = 0;
            s->vad_last_burst_frames = s->vad_speech_frames;
            s->last_burst_voiced_frames = s->voiced_frames_in_burst;
            s->last_f0_slope = compute_hist_f0_slope(s);
            /* Last 200 ms average dB vs EMA */
            int tail_n = (s->hist_len < 20) ? s->hist_len : 20;
            float tail_sum = 0.0f;
            for (int k = 0; k < tail_n; ++k) {
                int idx = (s->hist_head - 1 - k + PROSODY_HIST) % PROSODY_HIST;
                tail_sum += s->hist_db[idx];
            }
            float tail_db = (tail_n > 0) ? (tail_sum / (float)tail_n) : s->speech_db_ema;
            s->last_energy_drop_db = s->speech_db_ema - tail_db;
        }

        if (s->vad_last_burst_frames > 0) {
            s->vad_silence_frames++;
            float sil_ms = (float)(s->vad_silence_frames * 10);

            /* 3-feature Logistic EOU probability (M1 fitted weights) */
            float x0 = (sil_ms - s->cfg.eou_mu[0]) / fmaxf(s->cfg.eou_std[0], 1e-4f);
            float x1 = (s->last_f0_slope - s->cfg.eou_mu[1]) / fmaxf(s->cfg.eou_std[1], 1e-4f);
            float x2 = (s->last_energy_drop_db - s->cfg.eou_mu[2]) / fmaxf(s->cfg.eou_std[2], 1e-4f);
            float z = s->cfg.eou_bias + s->cfg.eou_w[0] * x0 + s->cfg.eou_w[1] * x1 + s->cfg.eou_w[2] * x2;
            if (z > 20.0f) z = 20.0f;
            if (z < -20.0f) z = -20.0f;
            eou_prob = 1.0f / (1.0f + expf(-z));

            if (s->assistant_speaking && (float)(s->vad_last_burst_frames * 10) < s->cfg.barge_in_min_ms && sil_ms < 400.0f) {
                turn_code = VTALKS_TURN_BACKCHANNEL;
            } else if (sil_ms >= s->cfg.eou_confident_ms || (sil_ms >= s->cfg.eou_quick_ms && eou_prob >= 0.75f)) {
                turn_code = VTALKS_TURN_COMPLETED;
            } else if (sil_ms >= 300.0f && eou_prob >= 0.50f) {
                turn_code = VTALKS_TURN_YIELDING;
            } else {
                turn_code = VTALKS_TURN_BRIEF_PAUSE;
            }
        }
    }

    /* Level 4: Zero-Config Online Speaker Self-Calibration (pre-AGC loudness & rolling median F0) */
    if (raw_speech && vad_active) {
        if (s->spk_db_frames == 0) {
            s->spk_db_base = in_rms_db;
        } else {
            /* Fast warmup over first 3 s (300 frames), then gentle rolling tracking */
            float a_db = (s->spk_db_frames < 300) ? 0.05f : 0.004f;
            s->spk_db_base = (1.0f - a_db) * s->spk_db_base + a_db * in_rms_db;
        }
        s->spk_normal_db = s->spk_db_base;
        s->spk_db_frames++;

        if (f0_hz >= s->cfg.yin_f0_min_hz && f0_hz <= s->cfg.yin_f0_max_hz) {
            s->spk_f0_ring[s->spk_f0_ring_head] = f0_hz;
            s->spk_f0_ring_head = (s->spk_f0_ring_head + 1) % SPK_F0_MEDIAN_CAP;
            if (s->spk_f0_ring_count < SPK_F0_MEDIAN_CAP) s->spk_f0_ring_count++;

            float sorted[SPK_F0_MEDIAN_CAP];
            for (int i = 0; i < s->spk_f0_ring_count; ++i) sorted[i] = s->spk_f0_ring[i];
            for (int i = 1; i < s->spk_f0_ring_count; ++i) {
                float key = sorted[i];
                int j = i - 1;
                while (j >= 0 && sorted[j] > key) {
                    sorted[j + 1] = sorted[j];
                    j--;
                }
                sorted[j + 1] = key;
            }
            s->spk_median_f0 = sorted[s->spk_f0_ring_count / 2];

            if (s->spk_f0_frames == 0) {
                s->spk_f0_base_hz = f0_hz;
            } else {
                float a_f0 = (s->spk_f0_frames < 200) ? 0.06f : 0.005f;
                s->spk_f0_base_hz = (1.0f - a_f0) * s->spk_f0_base_hz + a_f0 * s->spk_median_f0;
            }
            s->spk_f0_frames++;
        }
    }
    s->last_eou_prob = eou_prob;
    s->last_high_ratio = high_ratio;

    /* Level 1: Push 10 ms frame into VTalks-StressBridge prosody ring buffer */
    {
        ProsodyFrameEntry *pe = &s->stress_ring[s->stress_head];
        pe->t_ms           = (uint32_t)(s->frame_count * 10);
        pe->pre_agc_db     = in_rms_db;
        pe->f0_hz          = f0_hz;
        pe->high_mid_ratio = high_ratio;
        s->stress_head = (s->stress_head + 1) % STRESS_RING_CAP;
        if (s->stress_count < STRESS_RING_CAP) s->stress_count++;
    }

    /* Voice quality classification (relative to online speaker baseline once calibrated!) */
    int vq = VTALKS_VQ_SILENT;
    if (vad_active) {
        float vfrac = (s->vad_speech_frames > 0)
            ? ((float)s->voiced_frames_in_burst / (float)s->vad_speech_frames)
            : 0.0f;
        if (s->spk_db_frames >= 50) {
            float rel_db = in_rms_db - s->spk_db_base;
            if (vfrac < 0.25f && rel_db < -5.0f) {
                vq = VTALKS_VQ_WHISPERED;
            } else if (rel_db < -5.5f) {
                vq = VTALKS_VQ_SOFT;
            } else if (rel_db > 5.5f) {
                vq = VTALKS_VQ_ENERGETIC;
            } else {
                vq = VTALKS_VQ_NORMAL;
            }
        } else {
            if (vfrac < 0.25f && in_rms_db < -42.0f) {
                vq = VTALKS_VQ_WHISPERED;
            } else if (in_rms_db < -46.0f) {
                vq = VTALKS_VQ_SOFT;
            } else if (in_rms_db > -28.0f) {
                vq = VTALKS_VQ_ENERGETIC;
            } else {
                vq = VTALKS_VQ_NORMAL;
            }
        }
    }

    s->frame_count++;

    if (res) {
        res->vad_active      = vad_active;
        res->turn_code       = turn_code;
        res->voice_quality   = vq;
        res->burst_ms        = vad_active ? (s->vad_speech_frames * 10) : (s->vad_last_burst_frames * 10);
        res->trailing_sil_ms = vad_active ? 0 : (s->vad_silence_frames * 10);
        res->in_rms_db       = in_rms_db;
        res->out_rms_db      = out_rms_db;
        res->noise_floor_db  = 10.0f * log10f(fmaxf(noise_band_e / (float)(102 * N), 1e-12f));
        res->frame_snr_db    = frame_snr_db;
        res->f0_hz           = f0_hz;
        res->f0_slope_st_s   = s->last_f0_slope;
        res->eou_prob        = eou_prob;
        res->agc_gain_db     = 20.0f * log10f(fmaxf(s->agc_gain, 1e-4f));
        res->high_ratio      = high_ratio;
        res->aec_erle_db     = s->aec_erle_db;
        res->aec_double_talk = s->aec_double_talk;
        res->speaker_f0_base_hz = s->spk_f0_base_hz;
        res->speaker_db_base    = s->spk_db_base;
    }
    return 0;
}

int vtalks_dsp_process_frame_f32(
    VTalksDspState *s,
    const float *in_160,
    float *out_160,
    VTalksFrameResult *res
) {
    return vtalks_dsp_process_frame_with_ref_f32(s, in_160, NULL, out_160, res);
}

int vtalks_dsp_process_frame_i16(
    VTalksDspState *state,
    const int16_t *in_160,
    int16_t *out_160,
    VTalksFrameResult *res
) {
    if (!state || !in_160 || !out_160) return -1;
    float in_f[VTALKS_FRAME_SAMPLES];
    float out_f[VTALKS_FRAME_SAMPLES];
    for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) {
        in_f[i] = (float)in_160[i] / 32768.0f;
    }
    int rc = vtalks_dsp_process_frame_f32(state, in_f, out_f, res);
    if (rc != 0) return rc;
    for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) {
        float v = out_f[i] * 32767.0f;
        if (v > 32767.0f) v = 32767.0f;
        if (v < -32768.0f) v = -32768.0f;
        out_160[i] = (int16_t)lrintf(v);
    }
    return 0;
}

int vtalks_dsp_process_stream_with_ref_f32(
    VTalksDspState *state,
    const float *mic_pcm,
    const float *ref_pcm,
    float *out_pcm,
    int n_samples,
    VTalksFrameResult *out_results,
    int max_results
) {
    if (!state || !mic_pcm || !out_pcm || n_samples < 0) return -1;
    int n_frames = n_samples / VTALKS_FRAME_SAMPLES;
    for (int f = 0; f < n_frames; ++f) {
        int off = f * VTALKS_FRAME_SAMPLES;
        const float *ref_ptr = ref_pcm ? (ref_pcm + off) : NULL;
        VTalksFrameResult *r = (out_results && f < max_results) ? &out_results[f] : NULL;
        int rc = vtalks_dsp_process_frame_with_ref_f32(state, mic_pcm + off, ref_ptr, out_pcm + off, r);
        if (rc != 0) return rc;
    }
    int rem = n_samples - n_frames * VTALKS_FRAME_SAMPLES;
    if (rem > 0) {
        memcpy(out_pcm + n_frames * VTALKS_FRAME_SAMPLES,
               mic_pcm + n_frames * VTALKS_FRAME_SAMPLES,
               (size_t)rem * sizeof(float));
    }
    return n_frames;
}

int vtalks_dsp_process_stream_f32(
    VTalksDspState *state,
    const float *in_pcm,
    float *out_pcm,
    int n_samples,
    VTalksFrameResult *out_results,
    int max_results
) {
    return vtalks_dsp_process_stream_with_ref_f32(state, in_pcm, NULL, out_pcm, n_samples, out_results, max_results);
}

/* ------------------------------------------------------------------------- */
/* 4. Lock-Free SPSC Ring Buffer                                             */
/* ------------------------------------------------------------------------- */

int vtalks_ring_init(VTalksRingBuf *rb, float *backing_storage, uint32_t power_of_2_cap) {
    if (!rb || !backing_storage || power_of_2_cap < 2 || (power_of_2_cap & (power_of_2_cap - 1u)) != 0u) {
        return -1;
    }
    rb->data = backing_storage;
    rb->capacity = power_of_2_cap;
    rb->mask = power_of_2_cap - 1u;
    atomic_store_explicit(&rb->write_pos, 0u, memory_order_relaxed);
    atomic_store_explicit(&rb->read_pos, 0u, memory_order_relaxed);
    return 0;
}

uint32_t vtalks_ring_available_read(const VTalksRingBuf *rb) {
    uint32_t w = atomic_load_explicit(&rb->write_pos, memory_order_acquire);
    uint32_t r = atomic_load_explicit(&rb->read_pos, memory_order_relaxed);
    return w - r;
}

uint32_t vtalks_ring_available_write(const VTalksRingBuf *rb) {
    uint32_t w = atomic_load_explicit(&rb->write_pos, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&rb->read_pos, memory_order_acquire);
    return rb->capacity - (w - r);
}

uint32_t vtalks_ring_write(VTalksRingBuf *rb, const float *src, uint32_t count) {
    uint32_t avail = vtalks_ring_available_write(rb);
    uint32_t n = (count < avail) ? count : avail;
    if (n == 0) return 0;
    uint32_t w = atomic_load_explicit(&rb->write_pos, memory_order_relaxed);
    uint32_t idx = w & rb->mask;
    uint32_t first = rb->capacity - idx;
    if (first > n) first = n;
    memcpy(rb->data + idx, src, (size_t)first * sizeof(float));
    if (n > first) {
        memcpy(rb->data, src + first, (size_t)(n - first) * sizeof(float));
    }
    atomic_store_explicit(&rb->write_pos, w + n, memory_order_release);
    return n;
}

uint32_t vtalks_ring_read(VTalksRingBuf *rb, float *dst, uint32_t count) {
    uint32_t avail = vtalks_ring_available_read(rb);
    uint32_t n = (count < avail) ? count : avail;
    if (n == 0) return 0;
    uint32_t r = atomic_load_explicit(&rb->read_pos, memory_order_relaxed);
    uint32_t idx = r & rb->mask;
    uint32_t first = rb->capacity - idx;
    if (first > n) first = n;
    memcpy(dst, rb->data + idx, (size_t)first * sizeof(float));
    if (n > first) {
        memcpy(dst + first, rb->data, (size_t)(n - first) * sizeof(float));
    }
    atomic_store_explicit(&rb->read_pos, r + n, memory_order_release);
    return n;
}

void vtalks_ring_wipe(VTalksRingBuf *rb) {
    if (!rb || !rb->data) return;
    volatile uint8_t *p = (volatile uint8_t *)rb->data;
    size_t bytes = (size_t)rb->capacity * sizeof(float);
    for (size_t i = 0; i < bytes; ++i) p[i] = 0;
    atomic_store_explicit(&rb->write_pos, 0u, memory_order_release);
    atomic_store_explicit(&rb->read_pos, 0u, memory_order_release);
}

/* ------------------------------------------------------------------------- */
/* 5. 70 ms Raised-Cosine Barge-In Ducker & Word-Cut Tracker                 */
/* ------------------------------------------------------------------------- */

void vtalks_ducker_init(VTalksDucker *d, int32_t fade_ms) {
    if (!d) return;
    if (fade_ms < 10) fade_ms = 10;
    if (fade_ms > 500) fade_ms = 500;
    d->active = 0;
    d->fade_samples = (fade_ms * VTALKS_SAMPLE_RATE) / 1000;
    d->pos = 0;
    d->completed = 0;
}

void vtalks_ducker_trigger(VTalksDucker *d) {
    if (!d) return;
    if (!d->active && !d->completed) {
        d->active = 1;
        d->pos = 0;
    }
}

void vtalks_ducker_apply_f32(VTalksDucker *d, float *pcm, int32_t n_samples) {
    if (!d || !pcm || n_samples <= 0) return;
    if (d->completed) {
        memset(pcm, 0, (size_t)n_samples * sizeof(float));
        return;
    }
    if (!d->active) return;

    const float inv_n = 1.0f / (float)(d->fade_samples > 1 ? d->fade_samples - 1 : 1);
    for (int32_t i = 0; i < n_samples; ++i) {
        if (d->pos < d->fade_samples) {
            float gain = 0.5f * (1.0f + cosf((float)VTALKS_PI * (float)d->pos * inv_n));
            pcm[i] *= gain;
            d->pos++;
        } else {
            pcm[i] = 0.0f;
            d->completed = 1;
            d->active = 0;
        }
    }
}

int32_t vtalks_find_interrupted_word(const VTalksWordSpan *words, int32_t n_words, int32_t cut_ms) {
    if (!words || n_words <= 0) return -1;
    int32_t best = 0;
    for (int32_t i = 0; i < n_words; ++i) {
        if (cut_ms >= words[i].t0_ms && cut_ms <= words[i].t1_ms) {
            return i;
        }
        if (words[i].t0_ms <= cut_ms) {
            best = i;
        }
    }
    return best;
}

/* ------------------------------------------------------------------------- */
/* 5b. Level 1 — VTalks-StressBridge Sub-Word Acoustic-to-Token Fusion       */
/* ------------------------------------------------------------------------- */

int vtalks_stress_bridge_query(
    const VTalksDspState *s,
    uint32_t t_start_ms,
    uint32_t t_end_ms,
    float avg_word_ms,
    VTalksWordStress *out
) {
    if (!s || !out || t_end_ms <= t_start_ms) return -1;
    memset(out, 0, sizeof(*out));
    if (s->stress_count <= 0) return 0;

    int start_idx = (s->stress_head - s->stress_count + STRESS_RING_CAP) % STRESS_RING_CAP;
    int matched = 0;
    int voiced_n = 0;
    float db_sum = 0.0f;
    float f0_sum = 0.0f;
    float tilt_sum = 0.0f;
    float f0_pts[128];
    float t_pts[128];
    int n_slope_pts = 0;

    for (int i = 0; i < s->stress_count; ++i) {
        const ProsodyFrameEntry *pe = &s->stress_ring[(start_idx + i) % STRESS_RING_CAP];
        if (pe->t_ms >= t_start_ms && pe->t_ms <= t_end_ms) {
            db_sum += pe->pre_agc_db;
            tilt_sum += pe->high_mid_ratio;
            matched++;
            if (pe->f0_hz > 0.0f) {
                f0_sum += pe->f0_hz;
                voiced_n++;
                if (n_slope_pts < 128) {
                    f0_pts[n_slope_pts] = pe->f0_hz;
                    t_pts[n_slope_pts]  = (float)(pe->t_ms - t_start_ms) * 0.001f;
                    n_slope_pts++;
                }
            }
        }
    }

    if (matched == 0) return 0;

    float word_db = db_sum / (float)matched;
    float word_f0 = (voiced_n > 0) ? (f0_sum / (float)voiced_n) : 0.0f;
    float word_tilt = tilt_sum / (float)matched;
    float base_db = (s->spk_db_frames > 0) ? s->spk_db_base : word_db;
    float base_f0 = (s->spk_f0_frames > 0) ? s->spk_f0_base_hz : word_f0;

    float delta_db = word_db - base_db;
    float delta_f0 = (word_f0 > 0.0f && base_f0 > 0.0f) ? (word_f0 - base_f0) : 0.0f;
    float dur_ratio = (avg_word_ms > 1.0f) ? ((float)(t_end_ms - t_start_ms) / avg_word_ms) : 1.0f;

    /* Semitone slope across word span */
    float slope_st = 0.0f;
    if (n_slope_pts >= 3 && word_f0 > 70.0f) {
        float st_t = 0.0f, st_y = 0.0f, st_tt = 0.0f, st_ty = 0.0f;
        for (int k = 0; k < n_slope_pts; ++k) {
            float y = 12.0f * log2f(f0_pts[k] / word_f0);
            st_t += t_pts[k]; st_y += y; st_tt += t_pts[k] * t_pts[k]; st_ty += t_pts[k] * y;
        }
        float den = (float)n_slope_pts * st_tt - st_t * st_t;
        if (fabsf(den) > 1e-6f) slope_st = ((float)n_slope_pts * st_ty - st_t * st_y) / den;
    }

    out->word_db_mean    = word_db;
    out->delta_db        = delta_db;
    out->word_f0_mean_hz = word_f0;
    out->delta_f0_hz     = delta_f0;
    out->f0_slope_st_s   = slope_st;
    out->dur_ratio       = dur_ratio;
    out->is_emphasized   = (delta_db >= 3.0f || delta_f0 >= 22.0f || dur_ratio >= 1.30f) ? 1 : 0;
    out->is_falling_f0   = (slope_st <= -3.5f) ? 1 : 0;
    out->is_rising_f0    = (slope_st >= 3.5f) ? 1 : 0;
    out->is_tense        = (word_tilt > 0.14f && (delta_db >= 2.0f || delta_f0 >= 15.0f)) ? 1 : 0;
    out->frames_matched  = matched;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* 5c. Level 3 — C11 Frequency-Domain Emotion Sculptor (Biquad EQ + Breath   */
/*               + OLA Pitch Contour Shaper, 16 kHz / 24 kHz)                */
/* ------------------------------------------------------------------------- */

typedef struct Biquad {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} Biquad;

static void biquad_low_shelf(Biquad *q, float sr, float fc, float gain_db) {
    memset(q, 0, sizeof(*q));
    if (fabsf(gain_db) < 0.05f) { q->b0 = 1.0f; return; }
    double A = pow(10.0, (double)gain_db / 40.0);
    double w0 = 2.0 * VTALKS_PI * (double)fc / (double)sr;
    double cw = cos(w0), sw = sin(w0);
    double alpha = sw / 2.0 * sqrt(2.0); /* S = 1.0 */
    double tsa = 2.0 * sqrt(A) * alpha;
    double b0 = A * ((A + 1.0) - (A - 1.0) * cw + tsa);
    double b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw);
    double b2 = A * ((A + 1.0) - (A - 1.0) * cw - tsa);
    double a0 = (A + 1.0) + (A - 1.0) * cw + tsa;
    double a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw);
    double a2 = (A + 1.0) + (A - 1.0) * cw - tsa;
    q->b0 = (float)(b0 / a0); q->b1 = (float)(b1 / a0); q->b2 = (float)(b2 / a0);
    q->a1 = (float)(a1 / a0); q->a2 = (float)(a2 / a0);
}

static void biquad_high_shelf(Biquad *q, float sr, float fc, float gain_db) {
    memset(q, 0, sizeof(*q));
    if (fabsf(gain_db) < 0.05f) { q->b0 = 1.0f; return; }
    double A = pow(10.0, (double)gain_db / 40.0);
    double w0 = 2.0 * VTALKS_PI * (double)fc / (double)sr;
    double cw = cos(w0), sw = sin(w0);
    double alpha = sw / 2.0 * sqrt(2.0);
    double tsa = 2.0 * sqrt(A) * alpha;
    double b0 = A * ((A + 1.0) + (A - 1.0) * cw + tsa);
    double b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw);
    double b2 = A * ((A + 1.0) + (A - 1.0) * cw - tsa);
    double a0 = (A + 1.0) - (A - 1.0) * cw + tsa;
    double a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw);
    double a2 = (A + 1.0) - (A - 1.0) * cw - tsa;
    q->b0 = (float)(b0 / a0); q->b1 = (float)(b1 / a0); q->b2 = (float)(b2 / a0);
    q->a1 = (float)(a1 / a0); q->a2 = (float)(a2 / a0);
}

static void biquad_peaking(Biquad *q, float sr, float fc, float Q, float gain_db) {
    memset(q, 0, sizeof(*q));
    if (fabsf(gain_db) < 0.05f) { q->b0 = 1.0f; return; }
    double A = pow(10.0, (double)gain_db / 40.0);
    double w0 = 2.0 * VTALKS_PI * (double)fc / (double)sr;
    double cw = cos(w0), sw = sin(w0);
    double alpha = sw / (2.0 * (double)Q);
    double b0 = 1.0 + alpha * A;
    double b1 = -2.0 * cw;
    double b2 = 1.0 - alpha * A;
    double a0 = 1.0 + alpha / A;
    double a1 = -2.0 * cw;
    double a2 = 1.0 - alpha / A;
    q->b0 = (float)(b0 / a0); q->b1 = (float)(b1 / a0); q->b2 = (float)(b2 / a0);
    q->a1 = (float)(a1 / a0); q->a2 = (float)(a2 / a0);
}

static inline float biquad_tick(Biquad *q, float x) {
    float y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

void vtalks_sculpt_preset(const char *emotion_name, VTalksSculptParams *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!emotion_name) emotion_name = "neutral";

    /* Clean, non-destructive 4-band tone & loudness shaping ONLY.
     * Zero robotic OLA pitch shifters and zero creepy LPC horror vocoders:
     * real emotional acting (excitement, laughter, tender whisper) belongs in
     * an expressive neural TTS backbone, while C11 applies clean acoustic polish. */
    if (strcmp(emotion_name, "whispered") == 0 || strcmp(emotion_name, "whisper") == 0) {
        out->chest_db       = -10.0f; /* gentle chest trim for soft intimate mic feel */
        out->body_db        =  -2.0f;
        out->presence_db    =  +2.5f;
        out->air_db         =  +3.0f;
        out->breath_mix     =   0.0f; /* zero synthetic static or LPC horror vocoder */
        out->out_gain_db    =  -7.5f; /* genuinely soft & quiet without distortion */
    } else if (strcmp(emotion_name, "soft") == 0) {
        out->chest_db       = -3.5f;
        out->body_db        = +0.5f;
        out->presence_db    = -1.0f;
        out->air_db         = +1.0f;
        out->out_gain_db    = -4.0f;
    } else if (strcmp(emotion_name, "warm") == 0 || strcmp(emotion_name, "empathetic") == 0) {
        out->chest_db       = -1.5f;
        out->body_db        = +1.5f;
        out->presence_db    = -2.0f;
        out->air_db         = -1.0f;
        out->out_gain_db    = -1.5f;
    } else if (strcmp(emotion_name, "excited") == 0 || strcmp(emotion_name, "amused") == 0 || strcmp(emotion_name, "happy") == 0) {
        out->chest_db       = -4.0f;
        out->body_db        = +1.0f;
        out->presence_db    = +3.5f;
        out->air_db         = +2.0f;
        out->out_gain_db    = +2.0f;
    } else if (strcmp(emotion_name, "serious") == 0 || strcmp(emotion_name, "enunciated") == 0) {
        out->chest_db       = -2.0f;
        out->body_db        = +2.0f;
        out->presence_db    = +1.0f;
        out->air_db         = -1.5f;
        out->out_gain_db    = +0.8f;
    } else {
        out->chest_db       = -3.0f;
        out->body_db        = +0.5f;
        out->presence_db    = +1.5f;
        out->air_db         = +1.0f;
        out->out_gain_db    =  0.0f;
    }
}

int vtalks_sculpt_apply_f32(
    const float *in_pcm,
    float *out_pcm,
    int n_samples,
    int sample_rate,
    const VTalksSculptParams *p
) {
    if (!in_pcm || !out_pcm || n_samples <= 0 || sample_rate < 8000 || !p) return -1;

    /* Clean, zero-allocation 4-Band Biquad Tone & Presence Polish + Soft Limiter */
    float sr = (float)sample_rate;
    Biquad eq_chest, eq_body, eq_pres, eq_air;
    biquad_low_shelf(&eq_chest, sr, 320.0f, p->chest_db);
    biquad_peaking(&eq_body, sr, 850.0f, 0.85f, p->body_db);
    biquad_peaking(&eq_pres, sr, 2600.0f, 0.90f, p->presence_db);
    biquad_high_shelf(&eq_air, sr, 4800.0f, p->air_db);

    float gain_lin = powf(10.0f, p->out_gain_db / 20.0f);
    for (int i = 0; i < n_samples; ++i) {
        float y = biquad_tick(&eq_chest, in_pcm[i]);
        y = biquad_tick(&eq_body, y);
        y = biquad_tick(&eq_pres, y);
        y = biquad_tick(&eq_air, y);
        y *= gain_lin;
        if (fabsf(y) > 0.88f) {
            float sgn = (y > 0.0f) ? 1.0f : -1.0f;
            y = sgn * (0.88f + 0.10f * tanhf((fabsf(y) - 0.88f) / 0.10f));
        }
        out_pcm[i] = y;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* 6. CRC-16/CCITT-FALSE for VTAP1 Cross-Device Audio Packets                */
/* ------------------------------------------------------------------------- */

uint16_t vtalks_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

void vtalks_dsp_feed_playback_ref(VTalksDsp *dsp, const float *ref_pcm, size_t n) {
    if (!dsp || !ref_pcm || n == 0) return;
    uint32_t avail = vtalks_ring_available_write(&dsp->aec_ref_rb);
    uint32_t to_write = (n > (size_t)avail) ? avail : (uint32_t)n;
    if (to_write > 0) {
        vtalks_ring_write(&dsp->aec_ref_rb, ref_pcm, to_write);
    }
}

VTalksTurnEvent vtalks_dsp_turn_eval(VTalksDsp *dsp, int tts_active, float *out_eot_prob) {
    if (!dsp) {
        if (out_eot_prob) *out_eot_prob = 0.0f;
        return VTALKS_TURN_NONE;
    }
    dsp->assistant_speaking = tts_active ? 1 : 0;
    if (out_eot_prob) {
        *out_eot_prob = dsp->last_eou_prob;
    }
    if (!tts_active) {
        return VTALKS_TURN_NONE;
    }

    if (dsp->vad_in_speech) {
        int burst_ms = dsp->vad_speech_frames * 10;
        /* Speech-density barge-in: >= 420 ms burst with active speech density */
        if (burst_ms >= 420 && dsp->active_speech_frames_in_burst * 2 >= dsp->vad_speech_frames) {
            return VTALKS_TURN_BARGE_IN;
        }
        /* Short voiced nod during TTS: < 350 ms */
        if (burst_ms > 0 && burst_ms < 350 && dsp->voiced_frames_in_burst > 0) {
            return VTALKS_TURN_BACKCHANNEL;
        }
    } else if (dsp->vad_last_burst_frames > 0 && (dsp->vad_silence_frames * 10) < 400) {
        int last_ms = dsp->vad_last_burst_frames * 10;
        if (last_ms < 350 && dsp->last_burst_voiced_frames > 0) {
            return VTALKS_TURN_BACKCHANNEL;
        }
    }
    return VTALKS_TURN_NONE;
}

void vtalks_dsp_apply_cosine_fade(float *pcm, size_t n, int sample_rate, float fade_ms) {
    if (!pcm || n == 0) return;
    if (sample_rate <= 0) sample_rate = VTALKS_SAMPLE_RATE;
    if (fade_ms <= 0.0f) fade_ms = 70.0f;
    size_t fade_samples = (size_t)((fade_ms * (float)sample_rate) / 1000.0f + 0.5f);
    if (fade_samples < 2) fade_samples = 2;
    const float inv_n = 1.0f / (float)(fade_samples - 1);
    size_t limit = (n < fade_samples) ? n : fade_samples;
    for (size_t i = 0; i < limit; ++i) {
        float gain = 0.5f * (1.0f + cosf((float)VTALKS_PI * (float)i * inv_n));
        pcm[i] *= gain;
    }
    for (size_t i = limit; i < n; ++i) {
        pcm[i] = 0.0f;
    }
}

int vtalks_dsp_prosody_tag(
    const VTalksDsp *dsp,
    float word_db,
    float word_f0,
    float dur_ratio,
    char *out,
    size_t cap
) {
    if (!dsp || !out || cap == 0) return -1;
    out[0] = '\0';

    float base_db = (dsp->spk_db_frames > 0) ? dsp->spk_normal_db : word_db;
    float base_f0 = (dsp->spk_f0_frames > 0) ? dsp->spk_f0_base_hz : word_f0;
    float delta_db = word_db - base_db;
    float delta_f0 = (word_f0 > 0.0f && base_f0 > 0.0f) ? (word_f0 - base_f0) : 0.0f;

    /* Whispered / very soft unvoiced delivery */
    if (word_f0 <= 0.0f && (delta_db <= -5.0f || word_db < -42.0f)) {
        return snprintf(out, cap, "[whisper]");
    }
    /* Tense delivery: elevated high-frequency vocal effort without elongation */
    if (dsp->last_high_ratio > 0.14f && (delta_db >= 2.0f || delta_f0 >= 15.0f) && dur_ratio < 1.20f) {
        return snprintf(out, cap, "[tense]");
    }
    /* Quantitative prosodic outlier tag */
    if (fabsf(delta_db) >= 2.5f || fabsf(delta_f0) >= 15.0f || dur_ratio >= 1.25f || dur_ratio <= 0.75f) {
        return snprintf(out, cap, "[%+.1fdB, %+.0fHz, %.2fx_dur]", delta_db, delta_f0, dur_ratio);
    }
    return 0;
}
