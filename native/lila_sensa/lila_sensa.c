/*
 * lila_sensa.c — Standalone Pure-C11 Sensa Media & Vision Engine Adapter
 */

#include "lila_sensa.h"

#include <stdio.h>
#include <string.h>

#ifndef _WIN32
#  include <dlfcn.h>
#endif

static const char *const k_sensa_syms[] = {
    "sensa_connected_boxes",
    "sensa_motion_boxes_3frame",
    "sensa_extract_appearance",
    "sensa_linear_sum_assignment",
    "sensa_yolox_decode_nms",
    "sensa_spectral_denoise_c11",
    "sensa_rnnoise_enhance_c11",
    "sensa_bg_subtract_boxes"
};

int lila_sensa_init(LilaSensaState *s, const char *lib_path_override) {
    if (!s) return -1;
    memset(s, 0, sizeof(*s));

#ifndef _WIN32
    static const char *const k_candidates[] = {
        "/home/ticket/workspaces/lila/source/src/sensa/native/libsensa_native.so",
        "./src/sensa/native/libsensa_native.so",
        "./native/libsensa_native.so",
        "libsensa_native.so"
    };
    const char *chosen = NULL;
    void *h = NULL;
    if (lib_path_override && lib_path_override[0]) {
        h = dlopen(lib_path_override, RTLD_NOW | RTLD_LOCAL);
        if (h) chosen = lib_path_override;
    }
    for (size_t i = 0; !h && i < sizeof(k_candidates) / sizeof(k_candidates[0]); ++i) {
        h = dlopen(k_candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (h) chosen = k_candidates[i];
    }
    if (!h) return -1;

    int verified = 0;
    for (size_t i = 0; i < sizeof(k_sensa_syms) / sizeof(k_sensa_syms[0]); ++i) {
        if (dlsym(h, k_sensa_syms[i]) != NULL) verified++;
    }
    s->dl_handle        = h;
    s->loaded           = 1;
    s->kernels_verified = verified;
    snprintf(s->lib_path, sizeof(s->lib_path), "%s", chosen ? chosen : "");
    return 0;
#else
    (void)lib_path_override;
    return -1;
#endif
}

void lila_sensa_shutdown(LilaSensaState *s) {
    if (!s) return;
#ifndef _WIN32
    if (s->dl_handle) {
        dlclose(s->dl_handle);
        s->dl_handle = NULL;
    }
#endif
    s->loaded = 0;
    s->kernels_verified = 0;
}

int lila_sensa_status_json(const LilaSensaState *s, char *out_buf, size_t out_cap) {
    if (!s || !out_buf || out_cap < 128) return -1;
    return snprintf(
        out_buf, out_cap,
        "{\"module\":\"lila-sensa\",\"native_loaded\":%s,\"kernels_verified\":%d,\"kernels_total\":8,"
        "\"capabilities\":[\"connected_boxes\",\"motion_3frame\",\"appearance_67d\",\"hungarian_tracker\","
        "\"yolox_decode_nms\",\"spectral_denoise_stft\",\"rnnoise_enhance\",\"bg_subtract\"]}",
        s->loaded ? "true" : "false", s->kernels_verified
    );
}
