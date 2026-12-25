/*
 * lila_ui_state.c — Pure C11 OS-Independent Island UI State Machine
 */

#include "lila_ui_state.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define TWO_PI_F 6.28318530717958647692f

void lila_ui_init(LilaUiState *ui) {
    if (!ui) return;
    memset(ui, 0, sizeof(*ui));
    ui->mode = LILA_UI_IDLE;
    snprintf(ui->status_line, sizeof(ui->status_line), "Lila ready");
}

void lila_ui_tick(LilaUiState *ui, float dt_sec, float audio_level) {
    if (!ui) return;
    if (dt_sec < 0.0f) dt_sec = 0.0f;
    if (dt_sec > 0.1f) dt_sec = 0.1f;
    if (audio_level < 0.0f) audio_level = 0.0f;
    if (audio_level > 1.0f) audio_level = 1.0f;

    ui->audio_level = 0.70f * ui->audio_level + 0.30f * audio_level;

    float target = ui->expanded ? 1.0f : 0.0f;
    float alpha = 1.0f - expf(-14.0f * dt_sec);
    ui->expand_t += (target - ui->expand_t) * alpha;
    if (fabsf(target - ui->expand_t) < 0.002f) ui->expand_t = target;

    float speed = (ui->mode == LILA_UI_THINKING) ? 4.5f
                : (ui->mode == LILA_UI_SPEAKING || ui->mode == LILA_UI_LISTENING) ? 3.2f
                : 1.2f;
    ui->avatar_phase += speed * dt_sec;
    if (ui->avatar_phase >= TWO_PI_F) ui->avatar_phase -= TWO_PI_F;
}

void lila_ui_toggle_expand(LilaUiState *ui) {
    if (!ui) return;
    ui->expanded = ui->expanded ? 0 : 1;
}

void lila_ui_set_mode(LilaUiState *ui, LilaUiMode mode, const char *status_text) {
    if (!ui) return;
    ui->mode = mode;
    if (status_text) {
        snprintf(ui->status_line, sizeof(ui->status_line), "%s", status_text);
    }
}

void lila_ui_push_message(LilaUiState *ui, int is_lila, const char *text) {
    if (!ui || !text) return;
    LilaChatMsg *m = &ui->msgs[ui->msg_head];
    m->is_lila = is_lila ? 1 : 0;
    snprintf(m->text, sizeof(m->text), "%s", text);
    ui->msg_head = (ui->msg_head + 1) % LILA_UI_MAX_MSGS;
    if (ui->msg_count < LILA_UI_MAX_MSGS) ui->msg_count++;
}

LilaRect lila_ui_pill_rect(const LilaUiState *ui, int32_t screen_w, int32_t screen_h) {
    float t = ui ? ui->expand_t : 0.0f;
    int32_t w = (int32_t)(220.0f + t * (420.0f - 220.0f));
    int32_t h = (int32_t)(46.0f  + t * (340.0f - 46.0f));
    if (w > screen_w - 24) w = (screen_w > 120) ? (screen_w - 24) : 120;
    if (h > screen_h - 48) h = (screen_h > 120) ? (screen_h - 48) : 120;
    /* Top-center dynamic island placement (always comfortably on-screen!) */
    LilaRect r = {(screen_w - w) / 2, 12, w, h};
    return r;
}

LilaRect lila_ui_enroll_modal_rect(int32_t screen_w, int32_t screen_h) {
    int32_t w = 440;
    int32_t h = 320;
    if (w > screen_w - 32) w = (screen_w > 200) ? (screen_w - 32) : 200;
    if (h > screen_h - 32) h = (screen_h > 200) ? (screen_h - 32) : 200;
    LilaRect r = {(screen_w - w) / 2, (screen_h - h) / 2, w, h};
    return r;
}

void lila_ui_open_enroll_modal(LilaUiState *ui) {
    if (ui) ui->enroll_modal_open = 1;
}

void lila_ui_close_enroll_modal(LilaUiState *ui) {
    if (ui) ui->enroll_modal_open = 0;
}

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++; b++;
    }
    return (*a == '\0' && *b == '\0');
}

int lila_ui_validate_enroll_phrase(const char *p1, const char *p2, char *err_out, size_t err_cap) {
    if (!p1 || !p2) {
        if (err_out && err_cap) snprintf(err_out, err_cap, "Enter a private owner phrase.");
        return 0;
    }
    size_t len = strlen(p1);
    if (len < 6) {
        if (err_out && err_cap) snprintf(err_out, err_cap, "Phrase must be at least 6 characters.");
        return 0;
    }
    if (len > 512) {
        if (err_out && err_cap) snprintf(err_out, err_cap, "Phrase must be at most 512 characters.");
        return 0;
    }
    if (strcmp(p1, p2) != 0) {
        if (err_out && err_cap) snprintf(err_out, err_cap, "Phrases do not match.");
        return 0;
    }
    if (eq_ci(p1, "approve") || eq_ci(p1, "reject") || eq_ci(p1, "challenge")) {
        if (err_out && err_cap) snprintf(err_out, err_cap, "Words approve, reject, and challenge are reserved.");
        return 0;
    }
    if (err_out && err_cap) err_out[0] = '\0';
    return 1;
}
