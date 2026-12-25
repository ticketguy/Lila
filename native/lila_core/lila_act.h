/*
 * lila_act.h — Portable Pure-C11 Safe Action Layer & Changed-Frame Perception
 *
 * OS-independent (Linux, macOS, Windows, Android NDK, bare-metal MCUs):
 *   - Dry-run preview by default (live_mode = 0)
 *   - Emergency Kill Switch (Double-Esc / POST /act/kill)
 *   - Human Input Priority (1500 ms yield window)
 *   - Window-Scoped Private Mode (scoped_window filter)
 *   - Replayable 32-entry action trace ring
 *   - 64-bit perceptual difference hash (dHash) for changed-frame detection
 */

#ifndef LILA_ACT_H
#define LILA_ACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_ACT_MAX_TRACES 32
#define LILA_ACT_HUMAN_YIELD_MS 1500u

typedef struct {
    uint64_t seq;
    uint64_t timestamp_ms;
    char     device_id[48];
    char     action[24];
    int      x;
    int      y;
    char     text[128];
    int      dry_run;
    char     status[32];
} LilaActTrace;

typedef struct {
    int          live_mode;
    int          killed;
    uint64_t     last_human_input_ms;
    char         scoped_window[128];
    LilaActTrace traces[LILA_ACT_MAX_TRACES];
    int          trace_count;
    uint64_t     next_seq;
} LilaActEngine;

void lila_act_init(LilaActEngine *a);
void lila_act_set_mode(LilaActEngine *a, int live_mode, const char *scoped_window);
void lila_act_kill(LilaActEngine *a);
void lila_act_mark_human_input(LilaActEngine *a, uint64_t now_ms);
int  lila_act_human_override_active(const LilaActEngine *a, uint64_t now_ms);

/*
 * Records an action attempt in the trace ring and evaluates safety gates.
 * Returns:
 *   0  -> allowed to execute live
 *   1  -> dry-run preview (live_mode == 0)
 *  -1  -> blocked by emergency kill switch
 *  -2  -> blocked by human input priority
 */
int lila_act_record(
    LilaActEngine *a,
    uint64_t now_ms,
    const char *device_id,
    const char *action,
    int x,
    int y,
    const char *text,
    const char **out_status
);

int lila_act_status_json(const LilaActEngine *a, uint64_t now_ms, char *out, size_t cap);
int lila_act_is_known_action(const char *action);

/* Changed-frame perceptual hash (9x8 luma grid -> 64-bit dHash) */
uint64_t lila_frame_dhash64(const uint8_t *bgra, int width, int height, int stride);
int      lila_frame_hamming64(uint64_t a, uint64_t b);

#ifdef __cplusplus
}
#endif

#endif /* LILA_ACT_H */
