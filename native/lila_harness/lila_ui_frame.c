/*
 * lila_ui_frame.c — Typed frame store, snapshot freshness, mutation verifier
 */
#include "lila_ui_frame.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int ui_icontains(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}

static void ui_copy(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

void lila_ui_frame_store_init(LilaUiFrameStore *s) {
    if (s) memset(s, 0, sizeof(*s));
}

uint64_t lila_ui_frame_current_seq(const LilaUiFrameStore *s) {
    return s ? s->next_seq : 0;
}

int lila_ui_hamming64(uint64_t a, uint64_t b) {
    uint64_t x = a ^ b;
    int c = 0;
    while (x) { x &= (x - 1); c++; }
    return c;
}

const LilaUiFrame *lila_ui_frame_latest(const LilaUiFrameStore *s, const char *device_id) {
    if (!s || s->count <= 0) return NULL;
    const char *dev = (device_id && device_id[0]) ? device_id : "local";
    for (int n = 0; n < s->count; ++n) {
        int idx = (s->head - 1 - n + LILA_UI_FRAME_MAX * 2) % LILA_UI_FRAME_MAX;
        const LilaUiFrame *f = &s->frames[idx];
        if (strcmp(f->device_id, dev) == 0) return f;
    }
    return NULL;
}

int lila_ui_frame_latest_copy(const LilaUiFrameStore *s, const char *device_id, LilaUiFrame *out) {
    const LilaUiFrame *f = lila_ui_frame_latest(s, device_id);
    if (!f || !out) return 0;
    *out = *f;
    return 1;
}

uint64_t lila_ui_frame_publish(LilaUiFrameStore *s, const LilaUiFrame *f, uint64_t now_ms) {
    if (!s || !f) return 0;
    LilaUiFrame nf = *f;
    const char *dev = nf.device_id[0] ? nf.device_id : "local";
    ui_copy(nf.device_id, sizeof(nf.device_id), dev);

    const LilaUiFrame *prev = lila_ui_frame_latest(s, nf.device_id);
    if (prev) {
        int hd = lila_ui_hamming64(prev->dhash64, nf.dhash64);
        nf.changed_pct = (uint32_t)((hd * 100 + 32) / 64);
    } else {
        nf.changed_pct = 100u;
    }
    nf.seq = ++s->next_seq;
    nf.ts_ms = now_ms ? now_ms : nf.ts_ms;
    s->frames[s->head] = nf;
    s->head = (s->head + 1) % LILA_UI_FRAME_MAX;
    if (s->count < LILA_UI_FRAME_MAX) s->count++;
    return nf.seq;
}

int lila_ui_frame_fresh_after(const LilaUiFrameStore *s, const char *device_id,
                              uint64_t action_seq, LilaUiFrame *out) {
    const LilaUiFrame *f = lila_ui_frame_latest(s, device_id);
    if (!f || f->seq <= action_seq) return 0;
    if (out) *out = *f;
    return 1;
}

int lila_ui_snapshot_current(const LilaUiFrameStore *s, const char *device_id,
                             uint64_t snapshot_seq) {
    const LilaUiFrame *f = lila_ui_frame_latest(s, device_id);
    return (f && snapshot_seq > 0 && f->seq == snapshot_seq) ? 1 : 0;
}

int lila_ui_verify_mutation(const LilaUiFrame *before, const LilaUiFrame *after,
                            char *evidence, size_t evidence_cap) {
    if (evidence && evidence_cap) evidence[0] = '\0';
    if (!before || !after || after->seq <= before->seq) {
        if (evidence && evidence_cap) {
            snprintf(evidence, evidence_cap, "fresh_post_action_frame_required(before_seq=%llu)",
                     (unsigned long long)(before ? before->seq : 0));
        }
        return 0;
    }
    int fg_changed = (before->fg_window[0] && after->fg_window[0] &&
                      strcmp(before->fg_window, after->fg_window) != 0);
    int hd = lila_ui_hamming64(before->dhash64, after->dhash64);
    int sha_diff = (memcmp(before->sha256, after->sha256, 32) != 0);
    if (!fg_changed && !sha_diff && hd == 0) {
        if (evidence && evidence_cap) {
            snprintf(evidence, evidence_cap,
                     "screen_unchanged(after_seq=%llu dhash_hamming=0 changed_pct=%u %dx%d dpi=%d)",
                     (unsigned long long)after->seq, (unsigned)after->changed_pct,
                     after->width, after->height, after->dpi);
        }
        return -1;
    }
    if (evidence && evidence_cap) {
        snprintf(evidence, evidence_cap,
                 "fresh_frame_verified(after_seq=%llu dhash_hamming=%d changed_pct=%u %dx%d dpi=%d fg_changed=%d fg=%.80s)",
                 (unsigned long long)after->seq, hd, (unsigned)after->changed_pct,
                 after->width, after->height, after->dpi, fg_changed, after->fg_window);
    }
    return 1;
}

int lila_ui_verify_outcome(const LilaUiFrame *before, const LilaUiFrame *after,
                           const char *expected_fg_substr,
                           char *evidence, size_t evidence_cap) {
    if (evidence && evidence_cap) evidence[0] = '\0';
    if (!before || !after || after->seq <= before->seq) {
        if (evidence && evidence_cap) {
            snprintf(evidence, evidence_cap, "fresh_post_action_frame_required(before_seq=%llu)",
                     (unsigned long long)(before ? before->seq : 0));
        }
        return 0;
    }
    if (expected_fg_substr && expected_fg_substr[0]) {
        if (!after->fg_window[0]) {
            if (evidence && evidence_cap) {
                snprintf(evidence, evidence_cap,
                         "fg_window_unavailable_for_expected(%.64s after_seq=%llu)",
                         expected_fg_substr, (unsigned long long)after->seq);
            }
            return 0;
        }
        if (!ui_icontains(after->fg_window, expected_fg_substr)) {
            if (evidence && evidence_cap) {
                snprintf(evidence, evidence_cap,
                         "fg_window_mismatch(expected=%.64s actual=%.80s after_seq=%llu)",
                         expected_fg_substr, after->fg_window, (unsigned long long)after->seq);
            }
            return -1;
        }
        if (evidence && evidence_cap) {
            snprintf(evidence, evidence_cap,
                     "outcome_fg_verified(expected=%.64s actual=%.80s after_seq=%llu %dx%d dpi=%d)",
                     expected_fg_substr, after->fg_window, (unsigned long long)after->seq,
                     after->width, after->height, after->dpi);
        }
        return 1;
    }
    return lila_ui_verify_mutation(before, after, evidence, evidence_cap);
}

int lila_ui_verify_observation(const LilaUiFrame *frame, char *evidence, size_t evidence_cap) {
    if (evidence && evidence_cap) evidence[0] = '\0';
    if (!frame || frame->seq == 0) {
        if (evidence && evidence_cap) snprintf(evidence, evidence_cap, "no_frame_seq");
        return 0;
    }
    int nonzero = 0;
    for (int i = 0; i < 32; ++i) if (frame->sha256[i]) nonzero = 1;
    if (!nonzero) {
        if (evidence && evidence_cap) snprintf(evidence, evidence_cap, "frame_digest_missing(seq=%llu)",
                                               (unsigned long long)frame->seq);
        return 0;
    }
    if (evidence && evidence_cap) {
        snprintf(evidence, evidence_cap, "observation_verified(seq=%llu %dx%d fg=%.80s)",
                 (unsigned long long)frame->seq, frame->width, frame->height, frame->fg_window);
    }
    return 1;
}
