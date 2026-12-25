/*
 * lila_act.c — Portable Pure-C11 Safe Action Layer & Changed-Frame dHash
 */

#include "lila_act.h"

#include <stdio.h>
#include <string.h>

static void json_esc(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t o = 0;
    for (size_t i = 0; src[i] && o + 2 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[o++] = '\\';
            dst[o++] = (char)c;
        } else if (c == '\n') {
            if (o + 2 < cap) { dst[o++] = '\\'; dst[o++] = 'n'; }
        } else if (c == '\r') {
            if (o + 2 < cap) { dst[o++] = '\\'; dst[o++] = 'r'; }
        } else if (c >= 0x20) {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

void lila_act_init(LilaActEngine *a) {
    if (!a) return;
    memset(a, 0, sizeof(*a));
    a->live_mode = 1;
}

void lila_act_set_mode(LilaActEngine *a, int live_mode, const char *scoped_window) {
    if (!a) return;
    a->live_mode = live_mode ? 1 : 0;
    if (a->live_mode) a->killed = 0;
    if (scoped_window) {
        snprintf(a->scoped_window, sizeof(a->scoped_window), "%s", scoped_window);
    }
}

void lila_act_kill(LilaActEngine *a) {
    if (!a) return;
    a->live_mode = 0;
    a->killed = 1;
}

void lila_act_mark_human_input(LilaActEngine *a, uint64_t now_ms) {
    if (!a) return;
    a->last_human_input_ms = now_ms;
}

int lila_act_human_override_active(const LilaActEngine *a, uint64_t now_ms) {
    if (!a || a->last_human_input_ms == 0) return 0;
    if (now_ms < a->last_human_input_ms) return 0;
    return (now_ms - a->last_human_input_ms) < LILA_ACT_HUMAN_YIELD_MS ? 1 : 0;
}

int lila_act_record(
    LilaActEngine *a,
    uint64_t now_ms,
    const char *device_id,
    const char *action,
    int x,
    int y,
    const char *text,
    const char **out_status
) {
    if (!a) return -1;

    int rc = 0;
    const char *st = "executed";
    if (a->killed) {
        rc = -1;
        st = "blocked_kill_switch";
    } else if (lila_act_human_override_active(a, now_ms)) {
        rc = -2;
        st = "blocked_human_override";
    } else if (!a->live_mode) {
        rc = 1;
        st = "preview";
    }

    if (a->trace_count >= LILA_ACT_MAX_TRACES) {
        memmove(&a->traces[0], &a->traces[1],
                sizeof(LilaActTrace) * (LILA_ACT_MAX_TRACES - 1));
        a->trace_count = LILA_ACT_MAX_TRACES - 1;
    }

    LilaActTrace *t = &a->traces[a->trace_count++];
    memset(t, 0, sizeof(*t));
    t->seq = ++a->next_seq;
    t->timestamp_ms = now_ms;
    snprintf(t->device_id, sizeof(t->device_id), "%s",
             (device_id && device_id[0]) ? device_id : "local");
    snprintf(t->action, sizeof(t->action), "%s",
             (action && action[0]) ? action : "noop");
    t->x = x;
    t->y = y;
    snprintf(t->text, sizeof(t->text), "%s", text ? text : "");
    t->dry_run = (rc == 1) ? 1 : 0;
    snprintf(t->status, sizeof(t->status), "%s", st);

    if (out_status) *out_status = st;
    return rc;
}

int lila_act_status_json(const LilaActEngine *a, uint64_t now_ms, char *out, size_t cap) {
    if (!a || !out || cap == 0) return -1;
    char sw[256];
    json_esc(a->scoped_window, sw, sizeof(sw));
    int human = lila_act_human_override_active(a, now_ms);

    size_t o = (size_t)snprintf(
        out, cap,
        "{\"live_mode\":%s,\"killed\":%s,\"human_override\":%s,"
        "\"scoped_window\":\"%s\",\"trace_count\":%d,\"traces\":[",
        a->live_mode ? "true" : "false",
        a->killed ? "true" : "false",
        human ? "true" : "false",
        sw,
        a->trace_count
    );

    for (int i = 0; i < a->trace_count && o + 256 < cap; ++i) {
        const LilaActTrace *t = &a->traces[i];
        char dev_e[96], act_e[48], txt_e[256], st_e[64];
        json_esc(t->device_id, dev_e, sizeof(dev_e));
        json_esc(t->action, act_e, sizeof(act_e));
        json_esc(t->text, txt_e, sizeof(txt_e));
        json_esc(t->status, st_e, sizeof(st_e));
        o += (size_t)snprintf(
            out + o, cap - o,
            "%s{\"seq\":%llu,\"device_id\":\"%s\",\"action\":\"%s\","
            "\"x\":%d,\"y\":%d,\"text\":\"%s\",\"dry_run\":%s,\"status\":\"%s\"}",
            (i > 0) ? "," : "",
            (unsigned long long)t->seq,
            dev_e, act_e, t->x, t->y, txt_e,
            t->dry_run ? "true" : "false", st_e
        );
    }
    if (o + 3 < cap) {
        out[o++] = ']';
        out[o++] = '}';
        out[o] = '\0';
    }
    return 0;
}

int lila_act_is_known_action(const char *action) {
    if (!action || !action[0]) return 0;
    static const char *const k_actions[] = {
        "click", "double_click", "right_click", "move", "drag",
        "scroll", "key", "type", "clipboard_set", "clipboard_get", "noop"
    };
    for (size_t i = 0; i < sizeof(k_actions) / sizeof(k_actions[0]); ++i) {
        if (strcmp(action, k_actions[i]) == 0) return 1;
    }
    return 0;
}

uint64_t lila_frame_dhash64(const uint8_t *bgra, int width, int height, int stride) {
    if (!bgra || width <= 0 || height <= 0 || stride < width * 4) return 0;
    uint32_t grid[8][9];
    for (int gy = 0; gy < 8; ++gy) {
        int sy = (gy * height) / 8;
        if (sy >= height) sy = height - 1;
        const uint8_t *row = bgra + (size_t)sy * (size_t)stride;
        for (int gx = 0; gx < 9; ++gx) {
            int sx = (gx * width) / 9;
            if (sx >= width) sx = width - 1;
            const uint8_t *px = row + (size_t)sx * 4u;
            /* BT.601 luma approximation from BGRA */
            grid[gy][gx] = (uint32_t)px[2] * 77u + (uint32_t)px[1] * 150u + (uint32_t)px[0] * 29u;
        }
    }
    uint64_t hash = 0;
    int bit = 0;
    for (int gy = 0; gy < 8; ++gy) {
        for (int gx = 0; gx < 8; ++gx) {
            if (grid[gy][gx] > grid[gy][gx + 1]) {
                hash |= (1ULL << bit);
            }
            ++bit;
        }
    }
    return hash;
}

int lila_frame_hamming64(uint64_t a, uint64_t b) {
    uint64_t d = a ^ b;
    int cnt = 0;
    while (d) {
        d &= (d - 1ULL);
        ++cnt;
    }
    return cnt;
}
