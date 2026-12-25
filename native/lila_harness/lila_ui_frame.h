/*
 * lila_ui_frame.h — Typed frame store and freshness verifier for computer use
 *
 * Replaces the human-invented "did anything change?" flags in the daemon loop.
 * Every observation is a typed LilaUiFrame with a monotonic seq, perceptual
 * hash (dhash64), exact SHA-256 digest, and a handle to the stored image.
 * UI actions are verified only by a frame captured after the action.
 */
#ifndef LILA_UI_FRAME_H
#define LILA_UI_FRAME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_UI_FRAME_MAX 32
#define LILA_UI_DEVICE_CAP 48
#define LILA_UI_WINDOW_CAP 192
#define LILA_UI_HANDLE_CAP 64

typedef struct LilaUiFrame {
    uint64_t seq;             /* monotonic store sequence assigned on publish */
    uint64_t ts_ms;           /* capture time; 0 -> store fills with now */
    uint64_t dhash64;         /* 9x8 luma perceptual hash */
    uint8_t  sha256[32];      /* exact frame digest */
    int      width, height;
    int      dpi;
    int      monitor_index;
    int      vx, vy;
    uint32_t changed_pct;     /* percent of 64 dhash bits differing from previous frame of same device (0..100) */
    char     device_id[LILA_UI_DEVICE_CAP];
    char     fg_window[LILA_UI_WINDOW_CAP];
    char     handle[LILA_UI_HANDLE_CAP];
} LilaUiFrame;

typedef struct LilaUiFrameStore {
    LilaUiFrame frames[LILA_UI_FRAME_MAX];
    int         head;   /* index of next write */
    int         count;
    uint64_t    next_seq;
} LilaUiFrameStore;

void lila_ui_frame_store_init(LilaUiFrameStore *s);
uint64_t lila_ui_frame_current_seq(const LilaUiFrameStore *s);

/* Publish an observation. Assigns seq, fills ts_ms if 0, computes changed_pct
 * against the previous frame for the same device. Returns frame seq (>0). */
uint64_t lila_ui_frame_publish(LilaUiFrameStore *s, const LilaUiFrame *f, uint64_t now_ms);

const LilaUiFrame *lila_ui_frame_latest(const LilaUiFrameStore *s, const char *device_id);
int lila_ui_frame_latest_copy(const LilaUiFrameStore *s, const char *device_id, LilaUiFrame *out);

/* True when the latest frame for the device is newer than action_seq. */
int lila_ui_frame_fresh_after(const LilaUiFrameStore *s, const char *device_id,
                              uint64_t action_seq, LilaUiFrame *out);

/* A UI element id is bound to a snapshot seq; the snapshot is current only
 * while no newer frame has been published for the device. */
int lila_ui_snapshot_current(const LilaUiFrameStore *s, const char *device_id,
                             uint64_t snapshot_seq);

/* Verify a mutating UI action against before/after frames:
 *   1  verified     (fresh after-frame and visible change)
 *   0  unverified   (no after-frame newer than the action)
 *  -1  contradicted (fresh after-frame but identical content/dhash) */
int lila_ui_verify_mutation(const LilaUiFrame *before, const LilaUiFrame *after,
                            char *evidence, size_t evidence_cap);

/* Verify a mutating UI action against an expected foreground window substring (optional). */
int lila_ui_verify_outcome(const LilaUiFrame *before, const LilaUiFrame *after,
                           const char *expected_fg_substr,
                           char *evidence, size_t evidence_cap);

/* Verify a pure observation: verified when it has a real frame seq and digest. */
int lila_ui_verify_observation(const LilaUiFrame *frame, char *evidence, size_t evidence_cap);

int lila_ui_hamming64(uint64_t a, uint64_t b);

#ifdef __cplusplus
}
#endif

#endif /* LILA_UI_FRAME_H */
