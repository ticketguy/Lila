/*
 * test_vtalks_dsp.c — Strict C11 Unit, Accuracy, Latency & ASan/UBSan Tests
 */

#include "vtalks_dsp.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* Simple deterministic PRNG for reproducible tests */
static uint32_t g_rng = 0x20261213u;
static float rand_gauss(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        g_rng = g_rng * 1664525u + 1013904223u;
        s += ((float)(g_rng >> 8) / 16777216.0f) - 0.5f;
    }
    return s * 1.41421356f;
}

static void test_ring_buffer_and_vtap1(void) {
    assert(sizeof(VTalksPktHdr) == 16);
    const uint8_t check_str[] = "123456789";
    assert(vtalks_crc16_ccitt(check_str, 9) == 0x29B1u); /* standard CCITT-FALSE check vector */

    float storage[64];
    VTalksRingBuf rb;
    assert(vtalks_ring_init(&rb, storage, 64) == 0);
    assert(vtalks_ring_init(&rb, storage, 63) == -1); /* non-power-of-2 rejected */

    float in[40], out[40];
    for (int i = 0; i < 40; ++i) in[i] = (float)i + 0.5f;
    assert(vtalks_ring_write(&rb, in, 40) == 40);
    assert(vtalks_ring_available_read(&rb) == 40);
    assert(vtalks_ring_read(&rb, out, 25) == 25);
    for (int i = 0; i < 25; ++i) assert(out[i] == in[i]);

    /* Wrap-around write + read */
    assert(vtalks_ring_write(&rb, in, 40) == 40);
    assert(vtalks_ring_available_read(&rb) == 55);
    float tail[55];
    assert(vtalks_ring_read(&rb, tail, 55) == 55);
    for (int i = 0; i < 15; ++i) assert(tail[i] == in[25 + i]);
    for (int i = 0; i < 40; ++i) assert(tail[15 + i] == in[i]);

    vtalks_ring_wipe(&rb);
    for (int i = 0; i < 64; ++i) assert(storage[i] == 0.0f);
    printf("[PASS] test_ring_buffer_and_vtap1 (state_size=%zu bytes)\n", vtalks_dsp_state_size());
}

static void test_ducker_and_word_cut(void) {
    VTalksDucker d;
    vtalks_ducker_init(&d, 70);
    float buf[2400];
    for (int i = 0; i < 2400; ++i) buf[i] = 0.5f * sinf(2.0f * (float)M_PI * 220.0f * (float)i / 16000.0f);
    vtalks_ducker_trigger(&d);
    /* Apply in 10ms streaming frames */
    for (int f = 0; f < 15; ++f) {
        vtalks_ducker_apply_f32(&d, buf + f * 160, 160);
    }
    assert(d.completed == 1);
    /* After 70ms (1120 samples), must be exact zero with zero click */
    for (int i = 1120; i < 2400; ++i) assert(buf[i] == 0.0f);
    assert(fabsf(buf[1119]) < 1e-4f);

    VTalksWordSpan words[4] = {
        {0, 250}, {260, 520}, {530, 810}, {820, 1100}
    };
    assert(vtalks_find_interrupted_word(words, 4, 120) == 0);
    assert(vtalks_find_interrupted_word(words, 4, 650) == 2);
    assert(vtalks_find_interrupted_word(words, 4, 815) == 2); /* gap returns last spoken */
    assert(vtalks_find_interrupted_word(words, 4, 1500) == 3);
    printf("[PASS] test_ducker_and_word_cut (70ms smooth zero-click)\n");
}

static void test_denoise_yin_vad_and_speed(void) {
    /* Verify static-arena size fits easily on MCUs (< 96 KiB including 128ms MDF AEC + 10.24s StressBridge!) */
    size_t sz = vtalks_dsp_state_size();
    assert(sz < 96 * 1024);

    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    VTalksDspState *s = vtalks_dsp_create(&cfg);
    assert(s != NULL);

    /* Generate 4.0 s clip:
     *   0.0..1.0 s: stationary broadband noise (rms ~0.008)
     *   1.0..2.5 s: quiet 123 Hz voice WITH strong 2nd harmonic (tests octave-safe YIN!) + noise
     *   2.5..4.0 s: trailing silence + noise (tests EOU completion!)
     */
    const int total_frames = 400;
    const int n_samples = total_frames * VTALKS_FRAME_SAMPLES;
    float *in_pcm = (float *)calloc((size_t)n_samples, sizeof(float));
    float *out_pcm = (float *)calloc((size_t)n_samples, sizeof(float));
    VTalksFrameResult *results = (VTalksFrameResult *)calloc((size_t)total_frames, sizeof(VTalksFrameResult));
    assert(in_pcm && out_pcm && results);

    const float true_f0 = 123.0f;
    for (int i = 0; i < n_samples; ++i) {
        float t = (float)i / 16000.0f;
        float noise = 0.007f * rand_gauss();
        float sig = 0.0f;
        if (t >= 1.0f && t < 2.5f) {
            /* Intentionally strong 2nd harmonic (1.4x fundamental) to stress octave-safe YIN */
            sig = 0.018f * (
                1.0f * sinf(2.0f * (float)M_PI * true_f0 * t) +
                1.4f * sinf(2.0f * (float)M_PI * 2.0f * true_f0 * t) +
                0.8f * sinf(2.0f * (float)M_PI * 3.0f * true_f0 * t) +
                0.5f * sinf(2.0f * (float)M_PI * 4.0f * true_f0 * t)
            );
        }
        in_pcm[i] = noise + sig;
    }

    double t0 = now_ms();
    int n_proc = vtalks_dsp_process_stream_f32(s, in_pcm, out_pcm, n_samples, results, total_frames);
    double dt_ms = now_ms() - t0;
    assert(n_proc == total_frames);

    /* Check finite output, noise suppression, speech detection, octave-safe YIN, and EOU */
    double noise_in_e = 0.0, noise_out_e = 0.0;
    double speech_in_e = 0.0, speech_out_e = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        assert(isfinite(out_pcm[i]));
        if (i >= 4000 && i < 15000) { /* pure noise region after bootstrap */
            noise_in_e  += (double)in_pcm[i] * in_pcm[i];
            noise_out_e += (double)out_pcm[i] * out_pcm[i];
        } else if (i >= 18000 && i < 38000) { /* active speech */
            speech_in_e  += (double)in_pcm[i] * in_pcm[i];
            speech_out_e += (double)out_pcm[i] * out_pcm[i];
        }
    }
    double snr_in_db  = 10.0 * log10((speech_in_e / 20000.0) / (noise_in_e / 11000.0 + 1e-12));
    double snr_out_db = 10.0 * log10((speech_out_e / 20000.0) / (noise_out_e / 11000.0 + 1e-12));

    int vad_fp = 0, vad_tp = 0, f0_hits = 0, f0_octave_err = 0;
    double f0_err_sum = 0.0;
    int saw_completed = 0;

    for (int f = 0; f < total_frames; ++f) {
        if (f >= 25 && f < 95 && results[f].vad_active) vad_fp++;
        if (f >= 110 && f < 245) {
            if (results[f].vad_active) vad_tp++;
            if (results[f].f0_hz > 0.0f) {
                float err = fabsf(results[f].f0_hz - true_f0);
                f0_err_sum += err;
                f0_hits++;
                if (results[f].f0_hz > 200.0f) f0_octave_err++;
            }
        }
        if (f >= 330 && results[f].turn_code == VTALKS_TURN_COMPLETED) saw_completed = 1;
    }

    double ms_per_frame = dt_ms / (double)total_frames;
    double f0_mae = (f0_hits > 0) ? (f0_err_sum / (double)f0_hits) : 999.0;

    printf("[PASS] test_denoise_yin_vad_and_speed:\n");
    printf("       SNR: %.2f dB -> %.2f dB (+%.2f dB gain)\n", snr_in_db, snr_out_db, snr_out_db - snr_in_db);
    printf("       VAD: noise_FP=%d/70 | speech_TP=%d/135 | EOU_completed=%d\n", vad_fp, vad_tp, saw_completed);
    printf("       Octave-Safe YIN (123Hz w/ 1.4x 2nd harm): MAE=%.3f Hz (n=%d, 2x_octave_errs=%d)\n", f0_mae, f0_hits, f0_octave_err);
    printf("       C11 Speed: %.4f ms per 10ms frame (%.2fx faster than real-time)\n", ms_per_frame, 10.0 / ms_per_frame);
    fflush(stdout);

    assert(snr_out_db > snr_in_db + 4.0);
    assert(vad_fp == 0);
    assert(vad_tp >= 120);
    assert(saw_completed == 1);
    assert(f0_hits >= 100 && f0_mae < 2.0 && f0_octave_err == 0);

    free(in_pcm);
    free(out_pcm);
    free(results);
    vtalks_dsp_destroy(s);
}

static void test_mdf_aec_echo_and_double_talk(void) {
    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    cfg.enable_denoise = 0; /* isolate pure MDF AEC cancellation & DTD behavior */
    cfg.enable_agc     = 0;
    VTalksDspState *s = vtalks_dsp_create(&cfg);
    assert(s != NULL);
    vtalks_dsp_set_assistant_speaking(s, 1);

    /* 4.0 s full-duplex simulation:
     *   Far-end assistant speaker plays colored speech-like noise continuously (0..4.0 s).
     *   Room echo path = multi-tap reflection at 15 ms (0.45), 42 ms (-0.22), 85 ms (0.11).
     *   0.0..2.8 s: pure echo (AEC converges, measures ERLE dB).
     *   2.8..3.8 s: human user barges in at 140 Hz (double-talk!) -> AEC freezes & user voice survives!
     */
    const int total_frames = 400;
    const int n_samples = total_frames * VTALKS_FRAME_SAMPLES;
    float *ref = (float *)calloc((size_t)n_samples, sizeof(float));
    float *mic = (float *)calloc((size_t)n_samples, sizeof(float));
    float *out = (float *)calloc((size_t)n_samples, sizeof(float));
    VTalksFrameResult *res = (VTalksFrameResult *)calloc((size_t)total_frames, sizeof(VTalksFrameResult));
    assert(ref && mic && out && res);

    /* Colored far-end signal */
    float lp = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        lp = 0.7f * lp + 0.3f * (0.25f * rand_gauss());
        ref[i] = lp;
    }
    /* Convolve with 3-tap room impulse response (15ms=240, 42ms=672, 85ms=1360 samples) */
    for (int i = 0; i < n_samples; ++i) {
        float echo = 0.0f;
        if (i >= 240)  echo +=  0.45f * ref[i - 240];
        if (i >= 672)  echo += -0.22f * ref[i - 672];
        if (i >= 1360) echo +=  0.11f * ref[i - 1360];
        float near_end = 0.0f;
        float t = (float)i / 16000.0f;
        if (t >= 2.8f && t < 3.8f) {
            near_end = 0.14f * sinf(2.0f * (float)M_PI * 140.0f * t) +
                       0.09f * sinf(2.0f * (float)M_PI * 280.0f * t);
        }
        mic[i] = echo + near_end;
    }

    double t0 = now_ms();
    int n_proc = vtalks_dsp_process_stream_with_ref_f32(s, mic, ref, out, n_samples, res, total_frames);
    double dt_ms = now_ms() - t0;
    assert(n_proc == total_frames);

    /* Measure converged pure-echo ERLE over 1.5s..2.7s */
    double mic_e = 0.0, out_e = 0.0;
    for (int i = 24000; i < 43200; ++i) {
        assert(isfinite(out[i]));
        mic_e += (double)mic[i] * mic[i];
        out_e += (double)out[i] * out[i];
    }
    double erle_db = 10.0 * log10((mic_e + 1e-12) / (out_e + 1e-12));

    /* Check near-end double-talk survival & DTD activation over 2.9s..3.7s */
    int dtd_frames = 0;
    double dt_out_e = 0.0;
    for (int f = 290; f < 370; ++f) {
        if (res[f].aec_double_talk) dtd_frames++;
    }
    for (int i = 46400; i < 59200; ++i) {
        dt_out_e += (double)out[i] * out[i];
    }
    double dt_rms = sqrt(dt_out_e / 12800.0);

    printf("[PASS] test_mdf_aec_echo_and_double_talk:\n");
    printf("       128ms Multi-Tap Room Echo ERLE = %.2f dB | DTD frames = %d/80 | Near-End Barge-In RMS = %.4f\n",
           erle_db, dtd_frames, dt_rms);
    printf("       AEC + Pipeline Speed: %.4f ms per 10ms frame (%.1fx faster than real-time)\n",
           dt_ms / (double)total_frames, 10.0 / (dt_ms / (double)total_frames));
    fflush(stdout);

    assert(erle_db >= 15.0);
    assert(dtd_frames >= 20);
    assert(dt_rms >= 0.08);

    free(ref); free(mic); free(out); free(res);
    vtalks_dsp_destroy(s);
}

static void test_stress_bridge_cuda_code_problem(void) {
    /* Level 1 + Level 4 test: "I didn't say *SHE* stole my CUDA code"
     * Baseline words: 120 Hz, rms ~0.04, 250 ms each.
     * Emphasized word "SHE" at 1.10s..1.45s: 162 Hz (+42 Hz!), rms ~0.08 (+6 dB!), 350 ms (1.40x dur!).
     */
    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    VTalksDspState *s = vtalks_dsp_create(&cfg);
    assert(s != NULL);

    const int n_frames = 260; /* 2.6 s */
    const int n_samples = n_frames * VTALKS_FRAME_SAMPLES;
    float *in_pcm = (float *)calloc((size_t)n_samples, sizeof(float));
    float *out_pcm = (float *)calloc((size_t)n_samples, sizeof(float));
    assert(in_pcm && out_pcm);

    double ph = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        float t = (float)i / 16000.0f;
        float noise = 0.001f * rand_gauss();
        float sig = 0.0f;
        if (t >= 0.30f && t < 1.05f) {
            /* "I didn't say" -> baseline 120 Hz, amp 0.04 */
            ph += 2.0 * M_PI * 120.0 / 16000.0;
            sig = 0.04f * (sinf((float)ph) + 0.6f * sinf(2.0f * (float)ph));
        } else if (t >= 1.10f && t < 1.45f) {
            /* "*SHE*" -> emphasized 162 Hz (+42 Hz), amp 0.08 (+6 dB), 350 ms (1.40x dur) */
            ph += 2.0 * M_PI * 162.0 / 16000.0;
            sig = 0.08f * (sinf((float)ph) + 0.7f * sinf(2.0f * (float)ph));
        } else if (t >= 1.50f && t < 2.30f) {
            /* "stole my CUDA code" -> clean phase-integrated falling F0 122 -> 95 Hz */
            double f = 122.0 - 34.0 * ((double)t - 1.50);
            ph += 2.0 * M_PI * f / 16000.0;
            sig = 0.04f * (sinf((float)ph) + 0.6f * sinf(2.0f * (float)ph));
        }
        in_pcm[i] = noise + sig;
    }

    assert(vtalks_dsp_process_stream_f32(s, in_pcm, out_pcm, n_samples, NULL, 0) == n_frames);

    VTalksWordStress st_base, st_she;
    assert(vtalks_stress_bridge_query(s, 350, 600, 250.0f, &st_base) == 0);
    assert(vtalks_stress_bridge_query(s, 1100, 1450, 250.0f, &st_she) == 0);

    printf("[PASS] test_stress_bridge_cuda_code_problem:\n");
    printf("       base word: delta_db=%+.2f dB | delta_f0=%+.1f Hz | dur=%.2fx | emphasized=%d\n",
           st_base.delta_db, st_base.delta_f0_hz, st_base.dur_ratio, st_base.is_emphasized);
    printf("       *SHE*    : delta_db=%+.2f dB | delta_f0=%+.1f Hz | dur=%.2fx | emphasized=%d\n",
           st_she.delta_db, st_she.delta_f0_hz, st_she.dur_ratio, st_she.is_emphasized);
    fflush(stdout);

    assert(st_base.is_emphasized == 0);
    assert(st_she.is_emphasized == 1);
    assert(st_she.delta_db >= 3.0f && st_she.delta_f0_hz >= 25.0f && st_she.dur_ratio >= 1.35f);

    free(in_pcm); free(out_pcm);
    vtalks_dsp_destroy(s);
}

static void test_frequency_emotion_sculptor(void) {
    /* Verify all emotion presets produce finite audio, shift spectral tilt cleanly
     * (whisper cuts <320Hz chest & lifts >1.5kHz presence), and shift pitch up for excited! */
    const int sr = 24000;
    const int n = sr; /* 1.0 s voice-like harmonic signal */
    float *in_pcm = (float *)calloc((size_t)n, sizeof(float));
    float *out_wh = (float *)calloc((size_t)n, sizeof(float));
    float *out_ex = (float *)calloc((size_t)n, sizeof(float));
    assert(in_pcm && out_wh && out_ex);

    for (int i = 0; i < n; ++i) {
        float t = (float)i / (float)sr;
        in_pcm[i] = 0.25f * sinf(2.0f * (float)M_PI * 170.0f * t) +
                    0.08f * sinf(2.0f * (float)M_PI * 2400.0f * t);
    }

    VTalksSculptParams pw, pe;
    vtalks_sculpt_preset("whispered", &pw);
    vtalks_sculpt_preset("excited", &pe);
    assert(vtalks_sculpt_apply_f32(in_pcm, out_wh, n, sr, &pw) == 0);
    assert(vtalks_sculpt_apply_f32(in_pcm, out_ex, n, sr, &pe) == 0);

    double e_in = 0.0, e_wh = 0.0, e_ex = 0.0;
    for (int i = 0; i < n; ++i) {
        assert(isfinite(out_wh[i]) && isfinite(out_ex[i]));
        e_in += in_pcm[i] * in_pcm[i];
        e_wh += out_wh[i] * out_wh[i];
        e_ex += out_ex[i] * out_ex[i];
    }
    /* Whisper must be substantially softer than excited after chest-cut + -5.5 dB gain */
    assert(e_wh < e_in * 0.25);
    assert(e_ex > e_wh * 4.0);
    printf("[PASS] test_frequency_emotion_sculptor (whisper_rms=%.4f, excited_rms=%.4f)\n",
           sqrt(e_wh / n), sqrt(e_ex / n));
    fflush(stdout);

    free(in_pcm); free(out_wh); free(out_ex);
}

static void test_aec_feed_playback_ref_and_dtd_freeze(void) {
    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    cfg.enable_denoise = 0;
    cfg.enable_agc = 0;
    VTalksDsp *dsp = vtalks_dsp_create(&cfg);
    assert(dsp != NULL);
    vtalks_dsp_set_assistant_speaking(dsp, 1);

    /* 3.0 s: 0..1.8s pure echo (converge), 1.8..2.4s double-talk (DTD freeze), 2.4..3.0s pure echo (must still cancel >= 15 dB immediately) */
    const int total_frames = 300;
    const int n_samples = total_frames * VTALKS_FRAME_SAMPLES;
    float *ref = (float *)calloc((size_t)n_samples, sizeof(float));
    float *mic = (float *)calloc((size_t)n_samples, sizeof(float));
    float *out = (float *)calloc((size_t)n_samples, sizeof(float));
    assert(ref && mic && out);

    float lp = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        lp = 0.72f * lp + 0.28f * (0.25f * rand_gauss());
        ref[i] = lp;
    }
    for (int i = 0; i < n_samples; ++i) {
        float echo = 0.0f;
        if (i >= 200) echo += 0.42f * ref[i - 200];
        if (i >= 560) echo -= 0.18f * ref[i - 560];
        float near_end = 0.0f;
        float t = (float)i / 16000.0f;
        if (t >= 1.8f && t < 2.4f) {
            near_end = 0.16f * sinf(2.0f * (float)M_PI * 150.0f * t);
        }
        mic[i] = echo + near_end;
    }

    int dtd_hits = 0;
    for (int f = 0; f < total_frames; ++f) {
        int off = f * VTALKS_FRAME_SAMPLES;
        VTalksFrameResult res;
        vtalks_dsp_feed_playback_ref(dsp, ref + off, VTALKS_FRAME_SAMPLES);
        assert(vtalks_dsp_process_frame_f32(dsp, mic + off, out + off, &res) == 0);
        if (f >= 185 && f < 235 && res.aec_double_talk) {
            dtd_hits++;
        }
    }

    /* Post-DTD pure echo (2.5s..3.0s) must still have >= 15 dB ERLE because DTD froze weights */
    double mic_e = 0.0, out_e = 0.0;
    for (int i = 40000; i < n_samples; ++i) {
        mic_e += (double)mic[i] * mic[i];
        out_e += (double)out[i] * out[i];
    }
    double post_dtd_erle = 10.0 * log10((mic_e + 1e-12) / (out_e + 1e-12));
    printf("[PASS] test_aec_feed_playback_ref_and_dtd_freeze (post_dtd_erle=%.2f dB, dtd_hits=%d/50)\n",
           post_dtd_erle, dtd_hits);
    assert(dtd_hits >= 15);
    assert(post_dtd_erle >= 15.0);

    free(ref); free(mic); free(out);
    vtalks_dsp_destroy(dsp);
}

static void test_turn_eval_backchannel_vs_barge_in_and_fade(void) {
    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    VTalksDsp *dsp = vtalks_dsp_create(&cfg);
    assert(dsp != NULL);

    float in[VTALKS_FRAME_SAMPLES], out[VTALKS_FRAME_SAMPLES];
    VTalksFrameResult res;
    float eot_prob = 0.0f;
    double ph = 0.0;

    /* 150 ms noise bootstrap */
    for (int f = 0; f < 15; ++f) {
        for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) in[i] = 0.002f * rand_gauss();
        assert(vtalks_dsp_process_frame_f32(dsp, in, out, &res) == 0);
    }

    /* 220 ms voiced nod (< 350 ms) during TTS -> VTALKS_TURN_BACKCHANNEL */
    for (int f = 0; f < 22; ++f) {
        for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) {
            ph += 2.0 * M_PI * 135.0 / 16000.0;
            in[i] = 0.06f * (sinf((float)ph) + 0.5f * sinf(2.0f * (float)ph));
        }
        assert(vtalks_dsp_process_frame_f32(dsp, in, out, &res) == 0);
    }
    VTalksTurnEvent ev_bc = vtalks_dsp_turn_eval(dsp, 1, &eot_prob);
    assert(ev_bc == VTALKS_TURN_BACKCHANNEL);
    assert(eot_prob >= 0.0f && eot_prob <= 1.0f);

    /* Continue speech past 420 ms (another 300 ms -> total ~520 ms) -> VTALKS_TURN_BARGE_IN */
    for (int f = 0; f < 30; ++f) {
        for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) {
            ph += 2.0 * M_PI * 135.0 / 16000.0;
            in[i] = 0.06f * (sinf((float)ph) + 0.5f * sinf(2.0f * (float)ph));
        }
        assert(vtalks_dsp_process_frame_f32(dsp, in, out, &res) == 0);
    }
    VTalksTurnEvent ev_bi = vtalks_dsp_turn_eval(dsp, 1, &eot_prob);
    assert(ev_bi == VTALKS_TURN_BARGE_IN);

    /* 70 ms cosine fade-out helper */
    float fade_buf[2400];
    for (int i = 0; i < 2400; ++i) fade_buf[i] = 1.0f;
    vtalks_dsp_apply_cosine_fade(fade_buf, 2400, 16000, 70.0f);
    assert(fabsf(fade_buf[0] - 1.0f) < 1e-5f);
    assert(fabsf(fade_buf[560] - 0.5f) < 0.01f);
    for (int i = 1120; i < 2400; ++i) assert(fade_buf[i] == 0.0f);

    printf("[PASS] test_turn_eval_backchannel_vs_barge_in_and_fade (bc=%d, bi=%d, eot=%.2f)\n",
           (int)ev_bc, (int)ev_bi, eot_prob);
    vtalks_dsp_destroy(dsp);
}

static void test_prosody_tags_and_baseline(void) {
    VTalksDspConfig cfg;
    vtalks_dsp_default_config(&cfg);
    VTalksDsp *dsp = vtalks_dsp_create(&cfg);
    assert(dsp != NULL);

    float in[VTALKS_FRAME_SAMPLES], out[VTALKS_FRAME_SAMPLES];
    VTalksFrameResult res;
    double ph = 0.0;

    /* 150 ms noise + 1.0 s baseline 120 Hz speech */
    for (int f = 0; f < 15; ++f) {
        for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) in[i] = 0.001f * rand_gauss();
        assert(vtalks_dsp_process_frame_f32(dsp, in, out, &res) == 0);
    }
    for (int f = 0; f < 100; ++f) {
        for (int i = 0; i < VTALKS_FRAME_SAMPLES; ++i) {
            ph += 2.0 * M_PI * 120.0 / 16000.0;
            in[i] = 0.04f * (sinf((float)ph) + 0.5f * sinf(2.0f * (float)ph));
        }
        assert(vtalks_dsp_process_frame_f32(dsp, in, out, &res) == 0);
    }

    char tag[64];
    int n_out = vtalks_dsp_prosody_tag(
        dsp, res.speaker_db_base + 4.1f, res.speaker_f0_base_hz + 38.0f, 1.38f, tag, sizeof(tag)
    );
    assert(n_out > 0);
    assert(strcmp(tag, "[+4.1dB, +38Hz, 1.38x_dur]") == 0);

    int n_wh = vtalks_dsp_prosody_tag(dsp, res.speaker_db_base - 8.0f, 0.0f, 1.0f, tag, sizeof(tag));
    assert(n_wh > 0 && strcmp(tag, "[whisper]") == 0);

    int n_norm = vtalks_dsp_prosody_tag(dsp, res.speaker_db_base, res.speaker_f0_base_hz, 1.0f, tag, sizeof(tag));
    assert(n_norm == 0 && tag[0] == '\0');

    printf("[PASS] test_prosody_tags_and_baseline (base_f0=%.1f Hz, base_db=%.1f dB)\n",
           res.speaker_f0_base_hz, res.speaker_db_base);
    vtalks_dsp_destroy(dsp);
}

int main(void) {
    test_ring_buffer_and_vtap1();
    test_ducker_and_word_cut();
    test_denoise_yin_vad_and_speed();
    test_mdf_aec_echo_and_double_talk();
    test_aec_feed_playback_ref_and_dtd_freeze();
    test_turn_eval_backchannel_vs_barge_in_and_fade();
    test_prosody_tags_and_baseline();
    test_stress_bridge_cuda_code_problem();
    test_frequency_emotion_sculptor();
    printf("ALL C11 VTALKS_DSP TESTS PASSED!\n");
    return 0;
}
