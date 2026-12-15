/*
 * vtalks_audio.h — Portable Pure C11 Full-Duplex Audio Engine (PC / Mobile / MCU)
 *
 * Unifies hardware mic capture + speaker playback + live 10 ms C11 MDF AEC/RES
 * + instant 70 ms raised-cosine barge-in ducking in a zero-allocation callback.
 *
 * Build modes:
 *   - Default OS mode (Windows WASAPI, Linux ALSA/Pulse, macOS CoreAudio,
 *     Android AAudio, iOS): backed by single-header C11 `miniaudio.h`.
 *   - Bare-metal / MCU mode (`-DVTALKS_AUDIO_BAREMETAL_HAL`): zero OS dependencies;
 *     DMA/I2S ISR feeds 160-sample (10 ms @ 16 kHz) blocks directly into
 *     `vtalks_audio_pump_duplex_160()`.
 */

#ifndef VTALKS_AUDIO_H
#define VTALKS_AUDIO_H

#include <stddef.h>
#include <stdint.h>
#include "vtalks_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VTalksAudioEngine VTalksAudioEngine;

typedef struct VTalksAudioConfig {
    int   sample_rate;          /* must be 16000 (VTALKS_SAMPLE_RATE) */
    int   auto_barge_in_duck;   /* 1=auto 70ms cosine duck when C11 VAD triggers barge-in [default] */
    int   duck_fade_ms;         /* raised-cosine duck duration in ms (default 70) */
    int   enable_hardware_io;   /* 1=open OS duplex device via miniaudio, 0=virtual/HAL pump only */
    VTalksDspConfig dsp;        /* embedded C11 DSP config (AEC+RES+Denoise+VAD+YIN+StressBridge) */
} VTalksAudioConfig;

typedef struct VTalksAudioTelemetry {
    uint64_t frames_processed;      /* total 10 ms duplex frames processed */
    uint64_t playback_samples_sent; /* total speaker samples played (exact cut-word cursor!) */
    uint32_t barge_in_events;       /* count of auto or manual barge-in duck events */
    int32_t  assistant_speaking;    /* 1 while speaker playback ring is actively outputting speech */
    int32_t  ducking_active;        /* 1 during 70 ms raised-cosine fade-out */
    uint32_t playback_queued;       /* samples waiting in speaker SPSC ring */
    uint32_t clean_mic_available;   /* denoised/AEC samples ready in mic SPSC ring */
    VTalksFrameResult last_dsp;     /* latest 10 ms C11 DSP frame telemetry */
} VTalksAudioTelemetry;

void vtalks_audio_default_config(VTalksAudioConfig *cfg);

VTalksAudioEngine *vtalks_audio_create(const VTalksAudioConfig *cfg);
void               vtalks_audio_destroy(VTalksAudioEngine *eng);

/* Start/stop OS duplex hardware device (no-op success when enable_hardware_io=0 or bare-metal) */
int  vtalks_audio_start(VTalksAudioEngine *eng);
void vtalks_audio_stop(VTalksAudioEngine *eng);

/* Lock-free speaker queue (enqueue synthesized 16 kHz float32 TTS audio to play) */
uint32_t vtalks_audio_queue_playback_f32(VTalksAudioEngine *eng, const float *pcm, uint32_t count);

/* Lock-free clean mic read (read AEC + denoised 16 kHz float32 audio for ASR) */
uint32_t vtalks_audio_read_clean_mic_f32(VTalksAudioEngine *eng, float *dst, uint32_t max_count);

/* Trigger immediate 70 ms raised-cosine fade-out & flush remaining speaker queue */
void vtalks_audio_trigger_barge_in_duck(VTalksAudioEngine *eng);

/* Reset speaker playback cursor (call at start of a new assistant utterance) */
void vtalks_audio_reset_playback_cursor(VTalksAudioEngine *eng);

/* Query latest lock-free telemetry + StressBridge word emphasis */
void vtalks_audio_get_telemetry(const VTalksAudioEngine *eng, VTalksAudioTelemetry *out);
int  vtalks_audio_query_word_stress(
    const VTalksAudioEngine *eng,
    uint32_t t_start_ms,
    uint32_t t_end_ms,
    uint32_t avg_word_ms,
    VTalksWordStress *out
);

/*
 * Hard real-time 10 ms (160-sample) full-duplex pump.
 * Called internally by miniaudio's hardware duplex callback on PC/Mobile, OR directly
 * by I2S/DMA interrupts on Bare-Metal MCUs and deterministic unit tests!
 * Zero malloc, zero locks.
 */
void vtalks_audio_pump_duplex_160(
    VTalksAudioEngine *eng,
    const float *mic_in_160,
    float *speaker_out_160,
    float *clean_mic_out_160 /* optional, may be NULL */
);

#ifdef __cplusplus
}
#endif

#endif /* VTALKS_AUDIO_H */
