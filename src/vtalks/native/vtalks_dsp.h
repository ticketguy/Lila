/*
 * vtalks_dsp.h — Bare-Metal C11 Streaming Audio Front-End for vTalks
 *
 * Zero external dependencies (C11 + libm only). Zero hot-loop malloc.
 * Supports both static-arena initialization (MCU / embedded, ~28 KiB state)
 * and heap create/destroy (Python ctypes / Desktop / Mobile).
 *
 * Pipeline per 10 ms frame (160 samples @ 16,000 Hz):
 *   1. 80 Hz DC-blocking high-pass filter
 *   2. Causal STFT (N=512, hop=160) MCRA noise tracker + MMSE-Wiener denoiser
 *   3. Speech-gated AGC + soft limiter (normalizes quiet -52 dB desk mics cleanly)
 *   4. Post-denoise Adaptive Hybrid VAD (speech-band SNR + click guard + hangover)
 *   5. Octave-safe YIN F0 pitch tracker (70..320 Hz, 2x harmonic suppression)
 *   6. 3-feature Logistic EOU Turn-Taking + Backchannel vs. Barge-In classifier
 *   7. Lock-free SPSC ring buffer & 70 ms raised-cosine barge-in ducker
 */

#ifndef VTALKS_DSP_H
#define VTALKS_DSP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VTALKS_SAMPLE_RATE      16000
#define VTALKS_FRAME_SAMPLES    160   /* 10 ms @ 16 kHz */
#define VTALKS_FFT_N            512
#define VTALKS_FFT_BINS         257   /* N/2 + 1 */
#define VTALKS_YIN_WIN          400   /* 25 ms @ 16 kHz */
#define VTALKS_RING_DEFAULT_CAP 65536 /* ~4.1 s power-of-2 ring */

/* Turn-taking & speech state enum */
typedef enum VTalksTurnCode {
    VTALKS_TURN_SILENCE     = 0,
    VTALKS_TURN_SPEAKING    = 1,
    VTALKS_TURN_YIELDING    = 3,
    VTALKS_TURN_COMPLETED   = 4,
    VTALKS_TURN_BRIEF_PAUSE = 7
} VTalksTurnCode;

/* Deterministic turn-taking / barge-in & backchannel event */
typedef enum {
    VTALKS_TURN_NONE        = 0,
    VTALKS_TURN_BACKCHANNEL = 1,
    VTALKS_TURN_BARGE_IN    = 2
} VTalksTurnEvent;

/* Voice quality classification enum */
typedef enum VTalksVoiceQuality {
    VTALKS_VQ_SILENT    = 0,
    VTALKS_VQ_WHISPERED = 1,
    VTALKS_VQ_SOFT      = 2,
    VTALKS_VQ_NORMAL    = 3,
    VTALKS_VQ_ENERGETIC = 4
} VTalksVoiceQuality;

/* Cross-device VTAP1 16-byte binary audio wire header (PC / Mobile / MCU) */
typedef struct __attribute__((packed)) VTalksPktHdr {
    uint8_t  magic[4];      /* "VTAP" */
    uint8_t  version;       /* 1 */
    uint8_t  codec;         /* 0=PCM_S16LE_16K, 1=PCM_S16LE_8K, 2=OPUS, 3=ADPCM_IMA */
    uint16_t flags;         /* bit0=EOS, bit1=PRIVATE_OIA, bit2=HAS_REF_ECHO, bit3=VAD_HINT */
    uint32_t seq;           /* monotonic packet sequence */
    uint16_t payload_bytes; /* byte length following header */
    uint16_t crc16;         /* CRC-16/CCITT-FALSE over payload */
} VTalksPktHdr;

_Static_assert(sizeof(VTalksPktHdr) == 16, "VTAP1 wire header must be exactly 16 bytes");

/* Runtime configuration (defaults calibrated from M1 + M1b real-mic benchmark) */
typedef struct VTalksDspConfig {
    /* Acoustic Echo Cancellation (Partitioned-Block MDF, 128 ms tail + Double-Talk Detector) */
    int   enable_aec;           /* 1=on when ref_160 != NULL [default], 0=bypass */
    float aec_step_size;        /* NLMS step size mu (0.45) */
    float aec_dtd_ratio;        /* Double-talk freeze ratio (1.50) */

    /* Denoiser */
    int   enable_denoise;       /* 1=on [default], 0=bypass */
    float denoise_min_gain;     /* spectral floor, e.g. 0.055 (-25 dB) */
    float denoise_alpha_dd;     /* Ephraim-Malah decision-directed smoothing (0.94) */
    float denoise_over_sub;     /* noise over-subtraction factor (1.35) */

    /* Speech-gated AGC */
    int   enable_agc;           /* 1=on [default], 0=bypass */
    float agc_target_rms;       /* target speech RMS, e.g. 0.10 (-20 dBFS) */
    float agc_max_gain_lin;     /* max gain linear, e.g. 16.0 (+24 dB) */

    /* Hybrid Adaptive VAD */
    float vad_snr_voiced;       /* linear band-SNR threshold when voiced (2.5) */
    float vad_snr_unvoiced;     /* linear band-SNR threshold when unvoiced/whisper (4.8) */
    float vad_min_band_energy;  /* absolute speech-band energy floor after denoise */
    float vad_click_high_ratio; /* >3.8 kHz ratio above which unvoiced spikes are rejected (0.35) */
    int   vad_onset_frames;     /* consecutive 10ms frames to confirm onset (4 = 40ms) */
    int   vad_hangover_frames;  /* 10ms hangover frames after speech ends (12 = 120ms) */

    /* Octave-safe YIN F0 */
    float yin_f0_min_hz;        /* 70.0 Hz */
    float yin_f0_max_hz;        /* 300.0 Hz */
    float yin_threshold;        /* 0.18 */

    /* Turn-taking EOU & Barge-in (calibrated from M1 + M1b) */
    float eou_quick_ms;         /* 450 ms (early yield when prosody falls) */
    float eou_confident_ms;     /* 750 ms (turn completed) */
    float barge_in_min_ms;      /* 650 ms (sustained speech = barge-in; shorter = backchannel) */
    float eou_mu[3];            /* [pause_ms, f0_slope_st_s, energy_drop_db] */
    float eou_std[3];
    float eou_w[3];
    float eou_bias;
} VTalksDspConfig;

/* Per-10ms-frame output metrics & state */
typedef struct VTalksFrameResult {
    int32_t vad_active;         /* 1 if speech active, 0 if silence/noise */
    int32_t turn_code;          /* VTalksTurnCode */
    int32_t voice_quality;      /* VTalksVoiceQuality */
    int32_t burst_ms;           /* current/last active speech burst duration in ms */
    int32_t trailing_sil_ms;    /* trailing silence duration after speech in ms */
    float   in_rms_db;          /* raw input frame RMS (dBFS) */
    float   out_rms_db;         /* denoised+AGC output frame RMS (dBFS) */
    float   noise_floor_db;     /* adaptive noise floor estimate (dBFS) */
    float   frame_snr_db;       /* estimated speech-band SNR (dB) */
    float   f0_hz;              /* octave-safe YIN pitch (Hz, 0.0 if unvoiced) */
    float   f0_slope_st_s;      /* pre-pause pitch slope (semitones/sec) */
    float   eou_prob;           /* logistic P(EOU) in [0, 1] */
    float   agc_gain_db;        /* current AGC gain applied (dB) */
    float   high_ratio;         /* >3.8 kHz energy ratio (click indicator) */
    float   aec_erle_db;        /* Echo Return Loss Enhancement when AEC ref active (dB) */
    int32_t aec_double_talk;    /* 1 if user double-talk detected while assistant speaking */
    float   speaker_f0_base_hz; /* Level 4: online self-calibrated speaker median/EMA F0 (Hz) */
    float   speaker_db_base;    /* Level 4: online self-calibrated pre-AGC speech dB baseline */
} VTalksFrameResult;

/* Level 1: VTalks-StressBridge sub-word acoustic-to-token fusion result */
typedef struct VTalksWordStress {
    float   word_db_mean;       /* pre-AGC mean loudness over [t_start_ms, t_end_ms] */
    float   delta_db;           /* word_db_mean - speaker_db_base */
    float   word_f0_mean_hz;    /* mean voiced F0 over word span (0 if unvoiced) */
    float   delta_f0_hz;        /* word_f0_mean_hz - speaker_f0_base_hz */
    float   f0_slope_st_s;      /* pitch slope across word span (semitones/sec) */
    float   dur_ratio;          /* word_dur_ms / avg_word_ms */
    int32_t is_emphasized;      /* 1 if statistical acoustic outlier (stress/emphasis!) */
    int32_t is_falling_f0;      /* 1 if falling contour (declarative/final) */
    int32_t is_rising_f0;       /* 1 if rising contour (question/hesitation) */
    int32_t is_tense;           /* 1 if elevated spectral energy + pitch/loudness */
    int32_t frames_matched;     /* number of 10ms prosody frames fused */
} VTalksWordStress;

/* Opaque handle for heap users; static-arena users can query vtalks_dsp_state_size() */
typedef struct VTalksDspState VTalksDspState;
typedef struct VTalksDspState VTalksDsp;

/* Configuration defaults & static-arena size query */
void   vtalks_dsp_default_config(VTalksDspConfig *cfg);
size_t vtalks_dsp_state_size(void);

/* Static-arena / zero-malloc init (ideal for MCUs) */
int    vtalks_dsp_init(VTalksDspState *state, const VTalksDspConfig *cfg);
void   vtalks_dsp_reset(VTalksDspState *state);

/* Heap create/destroy (ideal for Python ctypes / Desktop / Mobile) */
VTalksDspState *vtalks_dsp_create(const VTalksDspConfig *cfg);
void            vtalks_dsp_destroy(VTalksDspState *state);

/* Notify DSP whether assistant is currently speaking (enables barge-in vs backchannel mode) */
void vtalks_dsp_set_assistant_speaking(VTalksDspState *state, int is_speaking);

/* Feed speaker playback reference PCM into pre-allocated AEC ring buffer (zero malloc) */
void vtalks_dsp_feed_playback_ref(VTalksDsp *dsp, const float *ref_pcm, size_t n);

/* Deterministic turn-taking / barge-in & backchannel reflex evaluation */
VTalksTurnEvent vtalks_dsp_turn_eval(VTalksDsp *dsp, int tts_active, float *out_eot_prob);

/* 70 ms raised-cosine fade-out helper (zero malloc) */
void vtalks_dsp_apply_cosine_fade(float *pcm, size_t n, int sample_rate, float fade_ms);

/* Emit VTalks-StressBridge prosody outlier tag (e.g. "[+4.1dB, +38Hz, 1.38x_dur]", "[whisper]", "[tense]") */
int vtalks_dsp_prosody_tag(const VTalksDsp *dsp, float word_db, float word_f0, float dur_ratio, char *out, size_t cap);

/*
 * Process one exact 10 ms frame (160 float32 samples in [-1, 1]) with optional
 * speaker playback reference ref_160 for C11 MDF Acoustic Echo Cancellation.
 * Stage order: AEC (when ref_160 != NULL) -> Causal Denoise -> Hybrid VAD -> Speech-Gated AGC.
 */
int vtalks_dsp_process_frame_with_ref_f32(
    VTalksDspState *state,
    const float *mic_160,
    const float *ref_160,
    float *out_160,
    VTalksFrameResult *res
);

int vtalks_dsp_process_frame_f32(
    VTalksDspState *state,
    const float *in_160,
    float *out_160,
    VTalksFrameResult *res
);

/* Convenience wrapper for int16_t PCM (160 samples) */
int vtalks_dsp_process_frame_i16(
    VTalksDspState *state,
    const int16_t *in_160,
    int16_t *out_160,
    VTalksFrameResult *res
);

/*
 * Batch-stream helper over an entire float32 buffer (n_samples) with optional
 * aligned speaker playback reference ref_pcm (may be NULL).
 */
int vtalks_dsp_process_stream_with_ref_f32(
    VTalksDspState *state,
    const float *mic_pcm,
    const float *ref_pcm,
    float *out_pcm,
    int n_samples,
    VTalksFrameResult *out_results,
    int max_results
);

int vtalks_dsp_process_stream_f32(
    VTalksDspState *state,
    const float *in_pcm,
    float *out_pcm,
    int n_samples,
    VTalksFrameResult *out_results,
    int max_results
);

/* --- Lock-Free Single-Producer Single-Consumer (SPSC) Float32 Ring Buffer --- */
typedef struct VTalksRingBuf {
    float   *data;
    uint32_t capacity; /* must be power of 2 */
    uint32_t mask;
    _Atomic uint32_t write_pos;
    _Atomic uint32_t read_pos;
} VTalksRingBuf;

int      vtalks_ring_init(VTalksRingBuf *rb, float *backing_storage, uint32_t power_of_2_cap);
uint32_t vtalks_ring_available_read(const VTalksRingBuf *rb);
uint32_t vtalks_ring_available_write(const VTalksRingBuf *rb);
uint32_t vtalks_ring_write(VTalksRingBuf *rb, const float *src, uint32_t count);
uint32_t vtalks_ring_read(VTalksRingBuf *rb, float *dst, uint32_t count);
void     vtalks_ring_wipe(VTalksRingBuf *rb); /* secure zero for PRIVATE_OIA */

/* --- 70 ms Raised-Cosine Barge-In Ducker & Word-Cut Lookup --- */
typedef struct VTalksWordSpan {
    int32_t t0_ms;
    int32_t t1_ms;
} VTalksWordSpan;

typedef struct VTalksDucker {
    int32_t active;
    int32_t fade_samples;
    int32_t pos;
    int32_t completed;
} VTalksDucker;

void vtalks_ducker_init(VTalksDucker *d, int32_t fade_ms);
void vtalks_ducker_trigger(VTalksDucker *d);
void vtalks_ducker_apply_f32(VTalksDucker *d, float *pcm, int32_t n_samples);

/* Returns index of word active (or last completed) at cut_ms, or -1 if empty */
int32_t vtalks_find_interrupted_word(const VTalksWordSpan *words, int32_t n_words, int32_t cut_ms);

/*
 * Level 1 — VTalks-StressBridge: query the C11 10ms prosody ring buffer over
 * [t_start_ms, t_end_ms] (aligned to Parakeet VTalksToken timestamps) and compute
 * emphasis/contour tags relative to the Level 4 online speaker baseline (< 0.05 ms).
 */
int vtalks_stress_bridge_query(
    const VTalksDspState *state,
    uint32_t t_start_ms,
    uint32_t t_end_ms,
    float avg_word_ms,
    VTalksWordStress *out
);

/*
 * Level 3 — Bare-Metal C11 Frequency-Domain Emotion Sculptor (Speaking Engine)
 * Shapes neural TTS output using measured human acoustic physics:
 *   - 4-band biquad spectral tilt (chest 90-350Hz, body 850Hz, presence 2.6kHz, air 5.2kHz)
 *   - Envelope-locked vocal-tract breath aspiration (for genuine whisper/intimate softness)
 *   - OLA pitch-contour shift (semitones + phrase arch) independent of speech speed
 */
typedef struct VTalksSculptParams {
    float pitch_shift_st;   /* macro pitch shift in semitones (e.g. +1.6 excited, -0.6 serious) */
    float phrase_arc_st;    /* gentle arch/fall across utterance (+0.6 lively, -0.8 warm fall) */
    float chest_db;         /* < 320 Hz low-shelf gain in dB (e.g. -14.0 whisper, -3.0 excited) */
    float body_db;          /* ~ 850 Hz core body peaking gain in dB */
    float presence_db;      /* ~ 2600 Hz human presence peaking gain in dB (+5.0 excited, +6.0 whisper) */
    float air_db;           /* > 4800 Hz high-shelf air gain in dB (+5.5 whisper, +3.0 excited) */
    float breath_mix;       /* 0.0..0.35 syllable-locked breathy aspiration (0.24 whisper, 0.05 warm) */
    float out_gain_db;      /* final loudness offset in dB (-6.0 whisper, +1.0 excited) */
} VTalksSculptParams;

/* Fill preset parameters by emotion name ("neutral","warm","amused","empathetic","excited","serious","soft","whispered") */
void vtalks_sculpt_preset(const char *emotion_name, VTalksSculptParams *out);

/* Apply C11 frequency-domain emotion sculpting to mono float32 PCM at sample_rate (16000 or 24000 Hz). */
int vtalks_sculpt_apply_f32(
    const float *in_pcm,
    float *out_pcm,
    int n_samples,
    int sample_rate,
    const VTalksSculptParams *params
);

/* CRC-16/CCITT-FALSE for VTAP1 packets */
uint16_t vtalks_crc16_ccitt(const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* VTALKS_DSP_H */
