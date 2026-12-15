/*
 * lila_sensa.h — Standalone Pure-C11 Sensa Media & Vision Engine Adapter
 *
 * Auto-discovered and registered on `lila_hub` (`LILA_MOD_SENSA`) with zero manual
 * settings. Dynamically loads `libsensa_native.so` (8 C11 vision, tracking, and
 * STFT/RNNoise audio DSP kernels) with zero Python dependency at runtime.
 */

#ifndef LILA_SENSA_H
#define LILA_SENSA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaSensaState {
    void *dl_handle;
    int   loaded;
    int   kernels_verified; /* out of 8 native C11 kernels */
    char  lib_path[256];
} LilaSensaState;

int  lila_sensa_init(LilaSensaState *s, const char *lib_path_override);
void lila_sensa_shutdown(LilaSensaState *s);
int  lila_sensa_status_json(const LilaSensaState *s, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_SENSA_H */
