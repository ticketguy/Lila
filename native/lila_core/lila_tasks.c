/*
 * lila_tasks.c — Pure C11 Background Autonomous Task & Event Engine
 */

#include "lila_tasks.h"
#include "../lila_system/lila_system.h"
#include "../lila_hal.h"

#include <stdio.h>
#include <string.h>

#ifndef _WIN32
#include <sys/stat.h>
#endif

static void json_esc(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 4 < cap; ++p) {
        if (*p == '"' || *p == '\\') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p >= 0x20u) { dst[o++] = (char)*p; }
    }
    dst[o] = '\0';
}

static uint64_t push_event(LilaTaskEngine *eng, const char *kind, const char *title, const char *detail) {
    if (!eng) return 0;
    if (eng->event_count >= LILA_MAX_EVENTS) {
        memmove(&eng->events[0], &eng->events[1], sizeof(LilaBgEvent) * (LILA_MAX_EVENTS - 1));
        eng->event_count = LILA_MAX_EVENTS - 1;
    }
    LilaBgEvent *ev = &eng->events[eng->event_count++];
    memset(ev, 0, sizeof(*ev));
    ev->seq = ++eng->next_seq;
    ev->timestamp_ms = lila_hal_now_ms();
    snprintf(ev->kind, sizeof(ev->kind), "%s", kind ? kind : "task");
    snprintf(ev->title, sizeof(ev->title), "%s", title ? title : "Lila Background");
    snprintf(ev->detail, sizeof(ev->detail), "%s", detail ? detail : "");
    return ev->seq;
}

uint64_t lila_tasks_emit_event(LilaTaskEngine *eng, const char *kind,
                               const char *title, const char *detail) {
    return push_event(eng, kind, title, detail);
}

void lila_tasks_ack_event(LilaTaskEngine *eng, uint64_t seq, int ok, const char *evidence) {
    if (!eng || seq == 0) return;
    for (int i = 0; i < eng->ack_count; ++i) {
        if (eng->acks[i].seq == seq) {
            eng->acks[i].acked = 1;
            eng->acks[i].ok = ok ? 1 : 0;
            snprintf(eng->acks[i].evidence, sizeof(eng->acks[i].evidence), "%.511s", evidence ? evidence : "");
            return;
        }
    }
    if (eng->ack_count >= LILA_MAX_EVENTS) {
        memmove(&eng->acks[0], &eng->acks[1], sizeof(LilaEventAck) * (LILA_MAX_EVENTS - 1));
        eng->ack_count = LILA_MAX_EVENTS - 1;
    }
    LilaEventAck *a = &eng->acks[eng->ack_count++];
    memset(a, 0, sizeof(*a));
    a->seq = seq;
    a->acked = 1;
    a->ok = ok ? 1 : 0;
    snprintf(a->evidence, sizeof(a->evidence), "%.511s", evidence ? evidence : "");
}

int lila_tasks_get_ack(const LilaTaskEngine *eng, uint64_t seq, int *out_ok, char *out_evidence, size_t cap) {
    if (!eng || seq == 0) return 0;
    for (int i = 0; i < eng->ack_count; ++i) {
        if (eng->acks[i].seq == seq && eng->acks[i].acked) {
            if (out_ok) *out_ok = eng->acks[i].ok;
            if (out_evidence && cap > 0) snprintf(out_evidence, cap, "%s", eng->acks[i].evidence);
            return 1;
        }
    }
    return 0;
}

void lila_tasks_init(LilaTaskEngine *eng) {
    if (!eng) return;
    memset(eng, 0, sizeof(*eng));
    eng->next_task_num = 1;
}

int lila_tasks_add(
    LilaTaskEngine *eng,
    const char *kind,
    const char *target,
    const char *message,
    uint32_t interval_sec,
    char *out_id,
    size_t out_id_cap
) {
    if (!eng || !kind || !kind[0]) return -1;
    int slot = -1;
    for (int i = 0; i < LILA_MAX_TASKS; ++i) {
        if (!eng->tasks[i].active) { slot = i; break; }
    }
    if (slot < 0) return -2;

    if (interval_sec == 0) interval_sec = (strcmp(kind, "reminder") == 0) ? 5u : 15u;
    LilaTask *t = &eng->tasks[slot];
    memset(t, 0, sizeof(*t));
    t->active = 1;
    snprintf(t->id, sizeof(t->id), "tsk_%u", eng->next_task_num++);
    snprintf(t->kind, sizeof(t->kind), "%s", kind);
    if (target) snprintf(t->target, sizeof(t->target), "%s", target);
    if (message) snprintf(t->message, sizeof(t->message), "%s", message);
    t->interval_sec = interval_sec;
    t->next_check_ms = lila_hal_now_ms() + (uint64_t)interval_sec * 1000ULL;
    t->one_shot = (strcmp(kind, "reminder") == 0) ? 1 : 0;

#ifndef _WIN32
    if (strcmp(kind, "file_watch") == 0 && t->target[0]) {
        struct stat st;
        if (stat(t->target, &st) == 0) {
            t->last_mtime = (uint64_t)st.st_mtime;
            t->last_size  = (uint64_t)st.st_size;
        }
    }
#endif
    if (out_id && out_id_cap > 0) snprintf(out_id, out_id_cap, "%s", t->id);
    return 0;
}

int lila_tasks_remove(LilaTaskEngine *eng, const char *task_id) {
    if (!eng || !task_id || !task_id[0]) return -1;
    for (int i = 0; i < LILA_MAX_TASKS; ++i) {
        if (eng->tasks[i].active && strcmp(eng->tasks[i].id, task_id) == 0) {
            memset(&eng->tasks[i], 0, sizeof(eng->tasks[i]));
            return 0;
        }
    }
    return -1;
}

int lila_tasks_tick(LilaTaskEngine *eng, LilaHub *hub) {
    if (!eng) return 0;
    uint64_t now = lila_hal_now_ms();
    int emitted = 0;

    for (int i = 0; i < LILA_MAX_TASKS; ++i) {
        LilaTask *t = &eng->tasks[i];
        if (!t->active || now < t->next_check_ms) continue;
        t->next_check_ms = now + (uint64_t)t->interval_sec * 1000ULL;

        if (strcmp(t->kind, "reminder") == 0) {
            push_event(eng, "reminder", "Reminder", t->message[0] ? t->message : t->target);
            emitted++;
            t->active = 0;
        } else if (strcmp(t->kind, "health_watch") == 0) {
            LilaSentinelSnapshot snap;
            lila_sentinel_collect("/", &snap);
            if (strcmp(snap.highest_tier, "normal") != 0 || snap.load_1m > (double)snap.cpu_cores * 1.5) {
                char msg[256];
                snprintf(msg, sizeof(msg), "Health %s: RAM free %llu MB, load %.2f",
                         snap.highest_tier, (unsigned long long)snap.mem_avail_mb, snap.load_1m);
                push_event(eng, "health_watch", "System Alert", msg);
                emitted++;
            }
        } else if (strcmp(t->kind, "file_watch") == 0 && t->target[0]) {
#ifndef _WIN32
            struct stat st;
            if (stat(t->target, &st) == 0) {
                if ((uint64_t)st.st_mtime != t->last_mtime || (uint64_t)st.st_size != t->last_size) {
                    if (t->last_mtime != 0 || t->last_size != 0) {
                        char msg[256];
                        snprintf(msg, sizeof(msg), "File changed: %.180s (%llu bytes)",
                                 t->target, (unsigned long long)st.st_size);
                        push_event(eng, "file_watch", "File Changed", msg);
                        emitted++;
                    }
                    t->last_mtime = (uint64_t)st.st_mtime;
                    t->last_size  = (uint64_t)st.st_size;
                }
            }
#endif
        } else if (strcmp(t->kind, "device_watch") == 0 && hub && t->target[0]) {
            (void)lila_hub_probe_devices(hub);
            for (int d = 0; d < hub->edge_count; ++d) {
                if (hub->edges[d].active && strcmp(hub->edges[d].node_id, t->target) == 0) {
                    if (t->last_route[0] && strcmp(t->last_route, hub->edges[d].active_route) != 0) {
                        char msg[256];
                        snprintf(msg, sizeof(msg), "Device %s route: %s -> %s",
                                 t->target, t->last_route, hub->edges[d].active_route);
                        push_event(eng, "device_watch", "Device Update", msg);
                        emitted++;
                    }
                    snprintf(t->last_route, sizeof(t->last_route), "%s", hub->edges[d].active_route);
                    break;
                }
            }
        }
    }
    return emitted;
}

int lila_tasks_list_json(const LilaTaskEngine *eng, char *out_buf, size_t out_cap) {
    if (!eng || !out_buf || out_cap < 32) return -1;
    size_t o = (size_t)snprintf(out_buf, out_cap, "{\"tasks\":[");
    int first = 1;
    for (int i = 0; i < LILA_MAX_TASKS && o + 256 < out_cap; ++i) {
        const LilaTask *t = &eng->tasks[i];
        if (!t->active) continue;
        char et[300], em[300];
        json_esc(t->target, et, sizeof(et));
        json_esc(t->message, em, sizeof(em));
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"id\":\"%s\",\"kind\":\"%s\",\"target\":\"%s\",\"message\":\"%s\",\"interval_sec\":%u}",
            first ? "" : ",", t->id, t->kind, et, em, t->interval_sec);
        first = 0;
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

int lila_tasks_events_json(const LilaTaskEngine *eng, uint64_t since_cursor, char *out_buf, size_t out_cap) {
    if (!eng || !out_buf || out_cap < 64) return -1;
    size_t o = (size_t)snprintf(out_buf, out_cap,
        "{\"schema_version\":\"1\",\"since_cursor\":%llu,\"next_cursor\":%llu,\"gap_detected\":false,\"events\":[",
        (unsigned long long)since_cursor, (unsigned long long)eng->next_seq);
    int first = 1;
    for (int i = 0; i < eng->event_count && o + 320 < out_cap; ++i) {
        const LilaBgEvent *ev = &eng->events[i];
        if (ev->seq <= since_cursor) continue;
        char et[96], ed[320];
        json_esc(ev->title, et, sizeof(et));
        json_esc(ev->detail, ed, sizeof(ed));
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"seq\":%llu,\"kind\":\"%s\",\"title\":\"%s\",\"detail\":\"%s\"}",
            first ? "" : ",", (unsigned long long)ev->seq, ev->kind, et, ed);
        first = 0;
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
