/*
 * lila_ui_state.h — 100% OS-Independent Pure C11 Lila Island UI State Machine
 *
 * Zero OS headers, zero malloc, fixed ~18 KiB footprint.
 * Shared identically by thin platform renderers:
 *   - Windows (Win32 / Direct2D): `lila_island_win32.c`
 *   - Linux (Wayland / X11), macOS (Metal / AppKit), Android / iOS, Embedded OLED
 */

#ifndef LILA_UI_STATE_H
#define LILA_UI_STATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_UI_MAX_MSGS    32
#define LILA_UI_MSG_CAP     256

typedef enum LilaUiMode {
    LILA_UI_IDLE             = 0,
    LILA_UI_LISTENING        = 1,
    LILA_UI_THINKING         = 2,
    LILA_UI_SPEAKING         = 3,
    LILA_UI_APPROVAL_PENDING = 4
} LilaUiMode;

typedef struct LilaRect {
    int32_t x, y, w, h;
} LilaRect;

typedef struct LilaChatMsg {
    int32_t is_lila; /* 1=Lila, 0=User */
    char    text[LILA_UI_MSG_CAP];
} LilaChatMsg;

typedef struct LilaUiState {
    int32_t     expanded;            /* 0=compact floating pill, 1=expanded chat island */
    int32_t     owner_enrolled;      /* 1=OIA enrolled, 0=needs enrollment */
    int32_t     enroll_modal_open;   /* 1=centered modal open */
    LilaUiMode  mode;
    float       expand_t;            /* smooth animation [0.0..1.0] */
    float       avatar_phase;        /* 0..2*pi pulse phase */
    float       audio_level;         /* [0.0..1.0] live mic/speaker VU meter */
    char        status_line[128];

    /* Bounded circular chat log (zero heap allocation!) */
    LilaChatMsg msgs[LILA_UI_MAX_MSGS];
    int32_t     msg_head;
    int32_t     msg_count;
} LilaUiState;

void lila_ui_init(LilaUiState *ui);
void lila_ui_tick(LilaUiState *ui, float dt_sec, float audio_level);
void lila_ui_toggle_expand(LilaUiState *ui);
void lila_ui_set_mode(LilaUiState *ui, LilaUiMode mode, const char *status_text);
void lila_ui_push_message(LilaUiState *ui, int is_lila, const char *text);

/* Guaranteed on-screen geometry for ANY monitor/resolution (never off-screen at 0,0!) */
LilaRect lila_ui_pill_rect(const LilaUiState *ui, int32_t screen_w, int32_t screen_h);
LilaRect lila_ui_enroll_modal_rect(int32_t screen_w, int32_t screen_h);

/* Enrollment modal open/close & client-side validation */
void lila_ui_open_enroll_modal(LilaUiState *ui);
void lila_ui_close_enroll_modal(LilaUiState *ui);
int  lila_ui_validate_enroll_phrase(const char *p1, const char *p2, char *err_out, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_UI_STATE_H */
