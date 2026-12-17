/*
 * test_lila_ui_state.c — Deterministic OS-Independent Tests for Pure C11 Island UI State
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "lila_ui_state.h"
#include "lila_qr.h"

int main(void) {
    LilaUiState ui;
    lila_ui_init(&ui);
    assert(ui.expanded == 0);
    assert(ui.enroll_modal_open == 0);

    /* Collapsed top-center pill on 1920x1080 */
    LilaRect r0 = lila_ui_pill_rect(&ui, 1920, 1080);
    assert(r0.x > 0 && r0.y == 12 && r0.w == 220 && r0.h == 46);

    /* Smooth expand animation */
    lila_ui_toggle_expand(&ui);
    for (int i = 0; i < 60; ++i) lila_ui_tick(&ui, 0.016f, 0.4f);
    assert(ui.expand_t > 0.98f);
    LilaRect r1 = lila_ui_pill_rect(&ui, 1920, 1080);
    assert(r1.w >= 415 && r1.h >= 335);

    /* Ownership enrollment modal ALWAYS strictly centered on screen (never off-screen at 0,0!) */
    LilaRect mr = lila_ui_enroll_modal_rect(1366, 768);
    assert(mr.x > 400 && mr.y > 200 && mr.x + mr.w < 1366 && mr.y + mr.h < 768);

    char err[128];
    assert(lila_ui_validate_enroll_phrase("short", "short", err, sizeof(err)) == 0);
    assert(lila_ui_validate_enroll_phrase("approve", "approve", err, sizeof(err)) == 0);
    assert(lila_ui_validate_enroll_phrase("my-good-phrase", "mismatch", err, sizeof(err)) == 0);
    assert(lila_ui_validate_enroll_phrase("my-good-phrase", "my-good-phrase", err, sizeof(err)) == 1);

    /* Circular chat ring wrap-around (40 messages into 32-slot zero-malloc ring) */
    for (int i = 0; i < 40; ++i) {
        lila_ui_push_message(&ui, i % 2, "Hello from pure C11 Island UI!");
    }
    assert(ui.msg_count == LILA_UI_MAX_MSGS);

    /* Pure-C11 QR Version 4-L encoder tests */
    uint8_t qr[LILA_QR_SIZE * LILA_QR_SIZE];
    assert(lila_qr_encode("http://192.168.1.42:8768/?pair=a1b2c3d4e5f6", qr) == 0);
    /* Top-left, top-right, bottom-left finder corners + centers */
    assert(qr[0 * LILA_QR_SIZE + 0] == 1 && qr[3 * LILA_QR_SIZE + 3] == 1);
    assert(qr[0 * LILA_QR_SIZE + (LILA_QR_SIZE - 1)] == 1 && qr[3 * LILA_QR_SIZE + (LILA_QR_SIZE - 4)] == 1);
    assert(qr[(LILA_QR_SIZE - 1) * LILA_QR_SIZE + 0] == 1 && qr[(LILA_QR_SIZE - 4) * LILA_QR_SIZE + 3] == 1);
    /* Alignment pattern center at (26,26) and dark module at (8,25) */
    assert(qr[26 * LILA_QR_SIZE + 26] == 1);
    assert(qr[25 * LILA_QR_SIZE + 8] == 1);
    /* Reject empty or >78-byte payload */
    assert(lila_qr_encode("", qr) == -1);
    assert(lila_qr_encode("1234567890123456789012345678901234567890123456789012345678901234567890123456789", qr) == -1);
    printf("[PASS] test_lila_qr (33x33 Version 4-L, finders + alignment + dark module verified)\n");

    printf("[PASS] test_lila_ui_state (state_size=%zu bytes, zero malloc, centered modal verified)\n",
           sizeof(LilaUiState));
    printf("ALL PURE C11 LILA_UI_STATE TESTS PASSED!\n");
    return 0;
}
