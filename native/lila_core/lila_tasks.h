/*
 * lila_tasks.h — Pure C11 Background Autonomous Task & Event Engine
 *
 * Fixed-slot, zero-dependency background scheduler for reminders, system health
 * watches, file watches, and connected device watches.
 */

#ifndef LILA_TASKS_H
#define LILA_TASKS_H

#include <stddef.h>
#include <stdint.h>
#include "../lila_hub/lila_hub.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_MAX_TASKS  16
#define LILA_MAX_EVENTS 64

typedef struct {
    int      active;
    char     id[24];
    char     kind[24];       /* "reminder", "health_watch", "file_watch", "device_watch" */
    char     target[256];
    char     message[256];
    uint32_t interval_sec;
    uint64_t next_check_ms;
    uint64_t last_mtime;
    uint64_t last_size;
    char     last_route[24];
    int      one_shot;
} LilaTask;

typedef struct {
    uint64_t seq;
    uint64_t timestamp_ms;
    char     kind[24];
    char     title[64];
    char     detail[256];
} LilaBgEvent;

typedef struct {
    uint64_t seq;
    int      acked;
    int      ok;
    char     evidence[512];
} LilaEventAck;

typedef struct {
    LilaTask     tasks[LILA_MAX_TASKS];
    LilaBgEvent  events[LILA_MAX_EVENTS];
    LilaEventAck acks[LILA_MAX_EVENTS];
    int          event_count;
    int          ack_count;
    uint64_t     next_seq;
    uint32_t     next_task_num;
} LilaTaskEngine;

void lila_tasks_init(LilaTaskEngine *eng);

int lila_tasks_add(
    LilaTaskEngine *eng,
    const char *kind,
    const char *target,
    const char *message,
    uint32_t interval_sec,
    char *out_id,
    size_t out_id_cap
);

int lila_tasks_remove(LilaTaskEngine *eng, const char *task_id);

uint64_t lila_tasks_emit_event(LilaTaskEngine *eng, const char *kind,
                               const char *title, const char *detail);

void lila_tasks_ack_event(LilaTaskEngine *eng, uint64_t seq, int ok, const char *evidence);
int  lila_tasks_get_ack(const LilaTaskEngine *eng, uint64_t seq, int *out_ok, char *out_evidence, size_t cap);

/* Evaluates due tasks; returns number of new events emitted */
int lila_tasks_tick(LilaTaskEngine *eng, LilaHub *hub);

int lila_tasks_list_json(const LilaTaskEngine *eng, char *out_buf, size_t out_cap);
int lila_tasks_events_json(const LilaTaskEngine *eng, uint64_t since_cursor, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_TASKS_H */
