/*
 * vtalks_audio.c — Portable Pure C11 Full-Duplex Audio Engine
 *
 * Compiles cleanly under `-O3 -std=c11 -Wall -Wextra -Werror` on Linux, Windows,
 * macOS, Android, iOS, and Bare-Metal MCUs (`-DVTALKS_AUDIO_BAREMETAL_HAL`).
 */

#include "vtalks_audio.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifndef VTALKS_AUDIO_BAREMETAL_HAL
#  define MINIAUDIO_IMPLEMENTATION
#  define MA_NO_DECODING
#  define MA_NO_ENCODING
#  define MA_NO_RESOURCE_MANAGER
#  define MA_NO_NODE_GRAPH
#  define MA_NO_GENERATION
#  if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#    pragma GCC diagnostic ignored "-Wunused-result"
#    pragma GCC diagnostic ignored "-Wpedantic"
#  endif
#  include "third_party/miniaudio.h"
#  if defined(__GNUC__) || defined(__clang__)
#    pragma GCC diagnostic pop
#  endif
#endif

#define AUDIO_RING_CAP 65536u /* ~4.1 s @ 16 kHz (power-of-2 lock-free SPSC) */
#define PI_F           3.14159265358979323846f

struct VTalksAudioEngine {
    VTalksAudioConfig cfg;

    /* Pre-allocated C11 DSP state (zero hot-loop malloc) */
    void *dsp_arena;
    VTalksDspState *dsp;

    /* Lock-free SPSC ring buffers */
    VTalksRingBuf play_ring;
    VTalksRingBuf mic_ring;
    float play_storage[AUDIO_RING_CAP];
    float mic_storage[AUDIO_RING_CAP];

    /* Barge-in raised-cosine ducking state (accessed inside real-time callback) */
    _Atomic int      duck_requested;
    int              duck_active;
    int              duck_pos;
    int              duck_total_samples;
    int              prev_turn_code;

    /* Atomic / lock-free counters & latest telemetry */
    _Atomic uint64_t frames_processed;
    _Atomic uint64_t playback_samples_sent;
    _Atomic uint32_t barge_in_events;
    _Atomic int      assistant_speaking;
    VTalksFrameResult last_dsp;

#ifndef VTALKS_AUDIO_BAREMETAL_HAL
    ma_device        ma_dev;
    int              ma_initialized;
    int              ma_started;
    /* Accumulator in case OS callback delivers frame count != 160 */
    float            cb_mic_accum[VTALKS_FRAME_SAMPLES];
    float            cb_spk_out[VTALKS_FRAME_SAMPLES];
    int              cb_accum_len;
#endif
};

void vtalks_audio_default_config(VTalksAudioConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate        = VTALKS_SAMPLE_RATE;
    cfg->auto_barge_in_duck = 1;
    cfg->duck_fade_ms       = 70;
    cfg->enable_hardware_io = 1;
    vtalks_dsp_default_config(&cfg->dsp);
}

void vtalks_audio_pump_duplex_160(
    VTalksAudioEngine *eng,
    const float *mic_in_160,
    float *speaker_out_160,
    float *clean_mic_out_160
) {
    if (!eng || !mic_in_160 || !speaker_out_160) return;

    const uint32_t N = VTALKS_FRAME_SAMPLES;
    float spk_buf[VTALKS_FRAME_SAMPLES];
    memset(spk_buf, 0, sizeof(spk_buf));

    /* 1. Pull up to 160 playback samples from lock-free speaker ring */
    uint32_t got = vtalks_ring_read(&eng->play_ring, spk_buf, N);
    int speaking = (got > 0) ? 1 : 0;

    /* Check manual barge-in duck request from control thread */
    if (atomic_exchange_explicit(&eng->duck_requested, 0, memory_order_acq_rel)) {
        if (speaking && !eng->duck_active) {
            eng->duck_active = 1;
            eng->duck_pos = 0;
            atomic_fetch_add_explicit(&eng->barge_in_events, 1, memory_order_relaxed);
        }
    }

    /* 2. Apply 70 ms raised-cosine barge-in fade-out directly inside callback */
    if (eng->duck_active) {
        int total = eng->duck_total_samples;
        if (total < 16) total = 1120;
        for (uint32_t i = 0; i < N; ++i) {
            if (eng->duck_pos < total) {
                float frac = (float)eng->duck_pos / (float)total;
                float g = 0.5f * (1.0f + cosf(PI_F * frac));
                spk_buf[i] *= g;
                eng->duck_pos++;
            } else {
                spk_buf[i] = 0.0f;
            }
        }
        if (eng->duck_pos >= total) {
            /* Fade complete: flush remaining queued playback cleanly */
            vtalks_ring_wipe(&eng->play_ring);
            eng->duck_active = 0;
            eng->duck_pos = 0;
            speaking = 0;
        }
    }

    memcpy(speaker_out_160, spk_buf, N * sizeof(float));
    atomic_store_explicit(&eng->assistant_speaking, speaking, memory_order_release);
    if (speaking && got > 0) {
        atomic_fetch_add_explicit(&eng->playback_samples_sent, (uint64_t)got, memory_order_relaxed);
    }

    /* 3. Run C11 full-duplex DSP: 128ms MDF AEC + RES -> Denoise -> Hybrid VAD -> YIN -> AGC */
    vtalks_dsp_set_assistant_speaking(eng->dsp, speaking);
    float clean_160[VTALKS_FRAME_SAMPLES];
    VTalksFrameResult res;
    memset(&res, 0, sizeof(res));
    vtalks_dsp_process_frame_with_ref_f32(
        eng->dsp,
        mic_in_160,
        speaking ? spk_buf : NULL,
        clean_160,
        &res
    );

    /* 4. Automatic sub-10ms hardware barge-in duck trigger! */
    if (eng->cfg.auto_barge_in_duck && speaking && !eng->duck_active) {
        if (res.turn_code == VTALKS_TURN_BARGE_IN && eng->prev_turn_code != VTALKS_TURN_BARGE_IN) {
            eng->duck_active = 1;
            eng->duck_pos = 0;
            atomic_fetch_add_explicit(&eng->barge_in_events, 1, memory_order_relaxed);
        }
    }
    eng->prev_turn_code = res.turn_code;
    eng->last_dsp = res;
    atomic_fetch_add_explicit(&eng->frames_processed, 1, memory_order_relaxed);

    /* 5. Push clean denoised/AEC mic frame to lock-free output ring */
    (void)vtalks_ring_write(&eng->mic_ring, clean_160, N);
    if (clean_mic_out_160) {
        memcpy(clean_mic_out_160, clean_160, N * sizeof(float));
    }
}

#ifndef VTALKS_AUDIO_BAREMETAL_HAL
static void ma_duplex_callback(ma_device *pDevice, void *pOutput, const void *pInput, ma_uint32 frameCount) {
    VTalksAudioEngine *eng = (VTalksAudioEngine *)pDevice->pUserData;
    float *out = (float *)pOutput;
    const float *in = (const float *)pInput;
    if (!eng || !out) return;
    memset(out, 0, (size_t)frameCount * sizeof(float));
    if (!in) return;

    ma_uint32 pos = 0;
    while (pos < frameCount) {
        int need = VTALKS_FRAME_SAMPLES - eng->cb_accum_len;
        int avail = (int)(frameCount - pos);
        int take = (avail < need) ? avail : need;
        memcpy(eng->cb_mic_accum + eng->cb_accum_len, in + pos, (size_t)take * sizeof(float));
        memcpy(out + pos, eng->cb_spk_out + eng->cb_accum_len, (size_t)take * sizeof(float));
        eng->cb_accum_len += take;
        pos += (ma_uint32)take;

        if (eng->cb_accum_len == VTALKS_FRAME_SAMPLES) {
            vtalks_audio_pump_duplex_160(eng, eng->cb_mic_accum, eng->cb_spk_out, NULL);
            eng->cb_accum_len = 0;
        }
    }
}
#endif

VTalksAudioEngine *vtalks_audio_create(const VTalksAudioConfig *cfg) {
    VTalksAudioEngine *eng = (VTalksAudioEngine *)calloc(1, sizeof(VTalksAudioEngine));
    if (!eng) return NULL;
    if (cfg) {
        eng->cfg = *cfg;
    } else {
        vtalks_audio_default_config(&eng->cfg);
    }
    if (eng->cfg.sample_rate <= 0) eng->cfg.sample_rate = VTALKS_SAMPLE_RATE;
    if (eng->cfg.duck_fade_ms <= 0) eng->cfg.duck_fade_ms = 70;
    eng->duck_total_samples = (eng->cfg.sample_rate * eng->cfg.duck_fade_ms) / 1000;

    size_t dsp_sz = vtalks_dsp_state_size();
    eng->dsp_arena = calloc(1, dsp_sz);
    if (!eng->dsp_arena) {
        free(eng);
        return NULL;
    }
    eng->dsp = (VTalksDspState *)eng->dsp_arena;
    if (vtalks_dsp_init(eng->dsp, &eng->cfg.dsp) != 0) {
        free(eng->dsp_arena);
        free(eng);
        return NULL;
    }

    vtalks_ring_init(&eng->play_ring, eng->play_storage, AUDIO_RING_CAP);
    vtalks_ring_init(&eng->mic_ring,  eng->mic_storage,  AUDIO_RING_CAP);
    atomic_init(&eng->duck_requested, 0);
    atomic_init(&eng->frames_processed, 0);
    atomic_init(&eng->playback_samples_sent, 0);
    atomic_init(&eng->barge_in_events, 0);
    atomic_init(&eng->assistant_speaking, 0);

#ifndef VTALKS_AUDIO_BAREMETAL_HAL
    if (eng->cfg.enable_hardware_io) {
        ma_device_config dcfg = ma_device_config_init(ma_device_type_duplex);
        dcfg.sampleRate              = (ma_uint32)eng->cfg.sample_rate;
        dcfg.periodSizeInFrames      = VTALKS_FRAME_SAMPLES; /* 10 ms hardware heartbeat! */
        dcfg.playback.format         = ma_format_f32;
        dcfg.playback.channels       = 1;
        dcfg.capture.format          = ma_format_f32;
        dcfg.capture.channels        = 1;
        dcfg.dataCallback            = ma_duplex_callback;
        dcfg.pUserData               = eng;
        if (ma_device_init(NULL, &dcfg, &eng->ma_dev) == MA_SUCCESS) {
            eng->ma_initialized = 1;
        }
    }
#endif
    return eng;
}

void vtalks_audio_destroy(VTalksAudioEngine *eng) {
    if (!eng) return;
    vtalks_audio_stop(eng);
#ifndef VTALKS_AUDIO_BAREMETAL_HAL
    if (eng->ma_initialized) {
        ma_device_uninit(&eng->ma_dev);
        eng->ma_initialized = 0;
    }
#endif
    vtalks_ring_wipe(&eng->play_ring);
    vtalks_ring_wipe(&eng->mic_ring);
    if (eng->dsp_arena) {
        memset(eng->dsp_arena, 0, vtalks_dsp_state_size());
        free(eng->dsp_arena);
    }
    free(eng);
}

int vtalks_audio_start(VTalksAudioEngine *eng) {
    if (!eng) return -1;
#ifndef VTALKS_AUDIO_BAREMETAL_HAL
    if (eng->cfg.enable_hardware_io) {
        if (!eng->ma_initialized) return -2;
        if (!eng->ma_started) {
            if (ma_device_start(&eng->ma_dev) != MA_SUCCESS) return -3;
            eng->ma_started = 1;
        }
    }
#endif
    return 0;
}

void vtalks_audio_stop(VTalksAudioEngine *eng) {
    if (!eng) return;
#ifndef VTALKS_AUDIO_BAREMETAL_HAL
    if (eng->ma_initialized && eng->ma_started) {
        ma_device_stop(&eng->ma_dev);
        eng->ma_started = 0;
    }
#endif
}

uint32_t vtalks_audio_queue_playback_f32(VTalksAudioEngine *eng, const float *pcm, uint32_t count) {
    if (!eng || !pcm || count == 0) return 0;
    return vtalks_ring_write(&eng->play_ring, pcm, count);
}

uint32_t vtalks_audio_read_clean_mic_f32(VTalksAudioEngine *eng, float *dst, uint32_t max_count) {
    if (!eng || !dst || max_count == 0) return 0;
    return vtalks_ring_read(&eng->mic_ring, dst, max_count);
}

void vtalks_audio_trigger_barge_in_duck(VTalksAudioEngine *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->duck_requested, 1, memory_order_release);
}

void vtalks_audio_reset_playback_cursor(VTalksAudioEngine *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->playback_samples_sent, 0, memory_order_release);
}

void vtalks_audio_get_telemetry(const VTalksAudioEngine *eng, VTalksAudioTelemetry *out) {
    if (!eng || !out) return;
    memset(out, 0, sizeof(*out));
    out->frames_processed      = atomic_load_explicit(&eng->frames_processed, memory_order_relaxed);
    out->playback_samples_sent = atomic_load_explicit(&eng->playback_samples_sent, memory_order_relaxed);
    out->barge_in_events       = atomic_load_explicit(&eng->barge_in_events, memory_order_relaxed);
    out->assistant_speaking    = atomic_load_explicit(&eng->assistant_speaking, memory_order_acquire);
    out->ducking_active        = eng->duck_active;
    out->playback_queued       = vtalks_ring_available_read(&eng->play_ring);
    out->clean_mic_available   = vtalks_ring_available_read(&eng->mic_ring);
    out->last_dsp              = eng->last_dsp;
}

int vtalks_audio_query_word_stress(
    const VTalksAudioEngine *eng,
    uint32_t t_start_ms,
    uint32_t t_end_ms,
    uint32_t avg_word_ms,
    VTalksWordStress *out
) {
    if (!eng || !eng->dsp) return -1;
    return vtalks_stress_bridge_query(eng->dsp, t_start_ms, t_end_ms, avg_word_ms, out);
}
