/*
 * lila_conversation.c — append-only conversation event log + context builder
 */
#include "lila_conversation.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <direct.h>
#  include <windows.h>
#  define conv_mkdir(p) _mkdir(p)
#else
#  include <sys/stat.h>
#  include <unistd.h>
#  define conv_mkdir(p) mkdir((p), 0700)
#endif

struct LilaConvStore {
    char          root[LILA_CONV_PATH_CAP];
    char          log_path[LILA_CONV_PATH_CAP];
    LilaConvEvent *events;
    int           count;
    int           cap;
    uint64_t      next_seq;
    int           load_errors;
};

static void csafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static uint64_t cnow_ms(void) {
#ifdef _WIN32
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u; u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
    return (uint64_t)((u.QuadPart - 116444736000000000ULL) / 10000ULL);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

static void mkdir_p(const char *path) {
    char tmp[LILA_CONV_PATH_CAP];
    csafe(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char sep = *p; *p = '\0';
            if (tmp[0]) conv_mkdir(tmp);
            *p = sep;
        }
    }
    if (tmp[0]) conv_mkdir(tmp);
}

static int jesc(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return 0;
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && o + 7 < cap; ++p) {
        if (*p == '"' || *p == '\\') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (*p >= 0x20u) dst[o++] = (char)*p;
    }
    dst[o] = '\0';
    return (int)o;
}

/* Find "key":"value" in a flat JSON line; writes unescaped value. */
static int jget(const char *line, const char *key, char *out, size_t cap) {
    if (!line || !key || !out || cap == 0) return 0;
    out[0] = '\0';
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            out[o++] = c;
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = '\0';
    return 1;
}

static int jget_u64(const char *line, const char *key, uint64_t *out) {
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (!isdigit((unsigned char)*p)) return 0;
    *out = (uint64_t)strtoull(p, NULL, 10);
    return 1;
}

static int append_event_mem(LilaConvStore *s, const LilaConvEvent *e) {
    if (s->count >= s->cap) {
        int ncap = s->cap ? s->cap * 2 : 64;
        LilaConvEvent *arr = (LilaConvEvent *)realloc(s->events, (size_t)ncap * sizeof(*arr));
        if (!arr) return -1;
        s->events = arr;
        s->cap = ncap;
    }
    s->events[s->count++] = *e;
    return 0;
}

static void parse_line(LilaConvStore *s, const char *line) {
    if (!line || !strstr(line, "\"role\"")) return;
    LilaConvEvent e;
    memset(&e, 0, sizeof(e));
    if (!jget(line, "event_id", e.id, sizeof(e.id))) return;
    (void)jget(line, "thread_id", e.thread, sizeof(e.thread));
    (void)jget(line, "session_id", e.session, sizeof(e.session));
    (void)jget(line, "role", e.role, sizeof(e.role));
    (void)jget(line, "content", e.content, sizeof(e.content));
    (void)jget(line, "project", e.project, sizeof(e.project));
    (void)jget(line, "topic", e.topic, sizeof(e.topic));
    (void)jget(line, "tool", e.tool, sizeof(e.tool));
    (void)jget(line, "target", e.target, sizeof(e.target));
    (void)jget(line, "status", e.status, sizeof(e.status));
    if (!jget_u64(line, "ts_ms", &e.ts_ms)) e.ts_ms = 0;
    if (!e.thread[0]) csafe(e.thread, sizeof(e.thread), "main");
    if (!e.role[0]) csafe(e.role, sizeof(e.role), "user");
    /* track numeric seq */
    if (e.id[0]) {
        const char *u = strrchr(e.id, '_');
        if (u) {
            unsigned long n = strtoul(u + 1, NULL, 10);
            if (n > s->next_seq) s->next_seq = n;
        }
    }
    if (append_event_mem(s, &e) != 0) s->load_errors++;
}

int lila_conv_reload(LilaConvStore *s) {
    if (!s) return -1;
    s->count = 0;
    s->next_seq = 0;
    s->load_errors = 0;
    FILE *f = fopen(s->log_path, "rb");
    if (!f) return 0;
    char *line = (char *)malloc(16384);
    if (!line) { fclose(f); return -1; }
    while (fgets(line, 16384, f)) parse_line(s, line);
    free(line);
    fclose(f);
    return s->count;
}

LilaConvStore *lila_conv_open(const char *root_dir, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root_dir || !root_dir[0]) {
        if (err && err_cap) csafe(err, err_cap, "missing_root_dir");
        return NULL;
    }
    LilaConvStore *s = (LilaConvStore *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    csafe(s->root, sizeof(s->root), root_dir);
    mkdir_p(s->root);
    snprintf(s->log_path, sizeof(s->log_path), "%.460s/events.jsonl", s->root);
    (void)lila_conv_reload(s);
    return s;
}

void lila_conv_close(LilaConvStore *s) {
    if (!s) return;
    free(s->events);
    free(s);
}

const char *lila_conv_root(const LilaConvStore *s) { return s ? s->root : ""; }
int lila_conv_count(const LilaConvStore *s) { return s ? s->count : 0; }

int lila_conv_append(LilaConvStore *s, const char *thread, const char *session,
                     const char *role, const char *content,
                     const char *project, const char *topic,
                     const char *tool, const char *target, const char *status,
                     uint64_t ts_ms, char out_id[LILA_CONV_EVENT_ID_CAP]) {
    if (!s || !content) return -1;
    LilaConvEvent e;
    memset(&e, 0, sizeof(e));
    s->next_seq++;
    snprintf(e.id, sizeof(e.id), "evt_%06llu", (unsigned long long)s->next_seq);
    csafe(e.thread, sizeof(e.thread), (thread && thread[0]) ? thread : "main");
    csafe(e.session, sizeof(e.session), session ? session : "");
    csafe(e.role, sizeof(e.role), (role && role[0]) ? role : "user");
    csafe(e.project, sizeof(e.project), project ? project : "");
    csafe(e.topic, sizeof(e.topic), topic ? topic : "");
    csafe(e.tool, sizeof(e.tool), tool ? tool : "");
    csafe(e.target, sizeof(e.target), target ? target : "");
    csafe(e.status, sizeof(e.status), status ? status : "");
    csafe(e.content, sizeof(e.content), content);
    e.ts_ms = ts_ms ? ts_ms : cnow_ms();

    char ec[4200];
    jesc(e.content, ec, sizeof(ec));
    char line[4600];
    int n = snprintf(line, sizeof(line),
        "{\"event_id\":\"%s\",\"thread_id\":\"%s\",\"session_id\":\"%s\",\"ts_ms\":%llu,"
        "\"role\":\"%s\",\"content\":\"%s\",\"project\":\"%s\",\"topic\":\"%s\","
        "\"tool\":\"%s\",\"target\":\"%s\",\"status\":\"%s\"}\n",
        e.id, e.thread, e.session, (unsigned long long)e.ts_ms,
        e.role, ec, e.project, e.topic, e.tool, e.target, e.status);
    if (n <= 0 || (size_t)n >= sizeof(line)) return -1;
    FILE *f = fopen(s->log_path, "ab");
    if (!f) return -2;
    size_t wn = fwrite(line, 1, (size_t)n, f);
    fflush(f);
    fclose(f);
    if (wn != (size_t)n) return -3;
    if (append_event_mem(s, &e) != 0) return -4;
    if (out_id) csafe(out_id, LILA_CONV_EVENT_ID_CAP, e.id);
    return 0;
}

/* ------------------------------------------------------------------ */
/* retrieval / context reconstruction                                 */
/* ------------------------------------------------------------------ */

static int toks_from(const char *t, char out[][20], int max, int *nt) {
    int n = 0;
    const char *p = t ? t : "";
    while (*p && n < max) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        int l = 0;
        while (*p && isalnum((unsigned char)*p)) {
            if (l < 19) out[n][l++] = (char)tolower((unsigned char)*p);
            p++;
        }
        out[n][l] = '\0';
        if (l >= 3) n++;
    }
    *nt = n;
    return n;
}

static int term_hits_ci(const char *hay, char toks[][20], int nt) {
    if (!hay) return 0;
    char low[LILA_CONV_CONTENT_CAP];
    size_t i = 0;
    for (; hay[i] && i + 1 < sizeof(low); ++i) low[i] = (char)tolower((unsigned char)hay[i]);
    low[i] = '\0';
    int hits = 0;
    for (int t = 0; t < nt; ++t) {
        if (toks[t][0] && strstr(low, toks[t])) hits++;
    }
    return hits;
}

int lila_conv_event_count(const LilaConvStore *s) { return s ? s->count : 0; }

const LilaConvEvent *lila_conv_event_at(const LilaConvStore *s, int idx) {
    if (!s || idx < 0 || idx >= s->count) return NULL;
    return &s->events[idx];
}

int lila_conv_related_context(const LilaConvStore *s, const char *thread,
                              const char *query, int max_tokens,
                              char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    out[0] = '\0';
    const char *th = (thread && thread[0]) ? thread : "main";
    char toks[10][20];
    int nt = 0;
    toks_from(query, toks, 10, &nt);
    if (nt == 0) return 0;
    int best[3] = { -1, -1, -1 };
    int best_score[3] = { 0, 0, 0 };
    for (int i = 0; i < s->count; ++i) {
        const LilaConvEvent *e = &s->events[i];
        if (strcmp(e->thread, th) == 0) continue;
        if (strcmp(e->role, "tool") == 0 || strcmp(e->role, "system") == 0) continue;
        int sc = term_hits_ci(e->content, toks, nt) + term_hits_ci(e->topic, toks, nt) * 2;
        if (sc <= 0) continue;
        for (int b = 0; b < 3; ++b) {
            if (sc > best_score[b]) {
                for (int sh = 2; sh > b; --sh) { best[sh] = best[sh - 1]; best_score[sh] = best_score[sh - 1]; }
                best[b] = i; best_score[b] = sc;
                break;
            }
        }
    }
    size_t o = 0;
    int added = 0;
    int budget = max_tokens > 0 ? max_tokens : 200;
    for (int b = 0; b < 3; ++b) {
        if (best[b] < 0) continue;
        const LilaConvEvent *e = &s->events[best[b]];
        char shot[160];
        size_t sl = strlen(e->content);
        if (sl > 150) sl = 150;
        memcpy(shot, e->content, sl);
        shot[sl] = '\0';
        for (char *p = shot; *p; ++p) if (*p == '\n' || *p == '\r') *p = ' ';
        if (o + 260 >= out_cap || (added > 0 && (int)(o / 4) > budget)) break;
        if (added == 0)
            o += (size_t)snprintf(out + o, out_cap - o,
                "[RELATED FROM OTHER THREADS — background recall, not the active conversation]\n");
        o += (size_t)snprintf(out + o, out_cap - o, "- [%s topic=%s] %s: %s\n",
                              e->thread, e->topic[0] ? e->topic : "main", e->role, shot);
        added++;
    }
    if (added == 0) { out[0] = '\0'; return 0; }
    return (int)o;
}

int lila_conv_reconstruct_context(const LilaConvStore *s, const char *thread,
                                  const char *query, int max_tokens,
                                  char *out, size_t out_cap) {
    if (!s || !out || out_cap < 128) return -1;
    const char *th = (thread && thread[0]) ? thread : "main";
    if (max_tokens <= 0) max_tokens = 500;
    size_t o = (size_t)snprintf(out, out_cap,
        "[CONVERSATION CONTEXT thread=%s]\n", th);
    int used = (int)(strlen(out) / 4);

    /* recent events in the active thread (last 16 meaningful events, newest first then reversed) */
    int idx[16];
    int nidx = 0;
    for (int i = s->count - 1; i >= 0 && nidx < 16; --i) {
        const LilaConvEvent *e = &s->events[i];
        if (strcmp(e->thread, th) != 0) continue;
        if (strcmp(e->role, "system") == 0) continue;
        idx[nidx++] = i;
    }
    for (int k = nidx - 1; k >= 0; --k) {
        const LilaConvEvent *e = &s->events[idx[k]];
        /* Collapse repeated identical events (e.g. a canned reply that was
           emitted many times) so the context never tells the model that one
           line is the normal answer. */
        int dup = 0;
        for (int k2 = k + 1; k2 < nidx; ++k2) {
            const LilaConvEvent *e2 = &s->events[idx[k2]];
            if (strcmp(e2->role, e->role) == 0 && strcmp(e2->content, e->content) == 0) { dup = 1; break; }
        }
        if (dup) continue;
        char shot[160];
        size_t sl = strlen(e->content);
        if (sl > 150) sl = 150;
        memcpy(shot, e->content, sl);
        shot[sl] = '\0';
        for (char *p = shot; *p; ++p) if (*p == '\n' || *p == '\r') *p = ' ';
        int cost = (int)(sl / 4) + 14;
        if (o + 220 >= out_cap || (used + cost > max_tokens && nidx > 2)) break;
        if (strcmp(e->role, "tool") == 0) {
            o += (size_t)snprintf(out + o, out_cap - o, "- %s tool=%s target=%s status=%s: %s\n",
                                  e->role, e->tool, e->target, e->status, shot);
        } else {
            o += (size_t)snprintf(out + o, out_cap - o, "- %s: %s\n", e->role, shot);
        }
        used += cost;
    }

    /* cross-thread semantic recall: events from other threads matching query terms */
    char toks[10][20];
    int nt = 0;
    toks_from(query, toks, 10, &nt);
    if (nt > 0) {
        int best[3] = { -1, -1, -1 };
        int best_score[3] = { 0, 0, 0 };
        for (int i = 0; i < s->count; ++i) {
            const LilaConvEvent *e = &s->events[i];
            if (strcmp(e->thread, th) == 0) continue;
            if (strcmp(e->role, "tool") == 0 || strcmp(e->role, "system") == 0) continue;
            int sc = term_hits_ci(e->content, toks, nt) + term_hits_ci(e->topic, toks, nt) * 2;
            if (sc <= 0) continue;
            for (int b = 0; b < 3; ++b) {
                if (sc > best_score[b]) {
                    for (int sh = 2; sh > b; --sh) { best[sh] = best[sh - 1]; best_score[sh] = best_score[sh - 1]; }
                    best[b] = i; best_score[b] = sc;
                    break;
                }
            }
        }
        int added = 0;
        for (int b = 0; b < 3; ++b) {
            if (best[b] < 0) continue;
            const LilaConvEvent *e = &s->events[best[b]];
            char shot[160];
            size_t sl = strlen(e->content);
            if (sl > 150) sl = 150;
            memcpy(shot, e->content, sl);
            shot[sl] = '\0';
            for (char *p = shot; *p; ++p) if (*p == '\n' || *p == '\r') *p = ' ';
            if (o + 260 >= out_cap) break;
            if (added == 0) o += (size_t)snprintf(out + o, out_cap - o, "[RELATED FROM OTHER THREADS]\n");
            o += (size_t)snprintf(out + o, out_cap - o, "- [%s topic=%s] %s: %s\n",
                                  e->thread, e->topic[0] ? e->topic : "main", e->role, shot);
            added++;
        }
    }
    return (int)o;
}

int lila_conv_threads_json(const LilaConvStore *s, char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    size_t o = (size_t)snprintf(out, out_cap, "{\"threads\":[");
    char seen[32][LILA_CONV_THREAD_CAP];
    int nseen = 0, first = 1;
    for (int i = 0; i < s->count && o + 200 < out_cap; ++i) {
        const LilaConvEvent *e = &s->events[i];
        int known = 0;
        for (int k = 0; k < nseen; ++k) if (strcmp(seen[k], e->thread) == 0) { known = 1; break; }
        if (known) continue;
        if (nseen >= 32) break;
        csafe(seen[nseen++], LILA_CONV_THREAD_CAP, e->thread);
        int cnt = 0;
        uint64_t last = 0;
        for (int j = 0; j < s->count; ++j) {
            if (strcmp(s->events[j].thread, e->thread) == 0) { cnt++; if (s->events[j].ts_ms > last) last = s->events[j].ts_ms; }
        }
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"thread_id\":\"%s\",\"events\":%d,\"last_ts_ms\":%llu}",
            first ? "" : ",", e->thread, cnt, (unsigned long long)last);
        first = 0;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

int lila_conv_events_json(const LilaConvStore *s, const char *thread, int limit,
                          char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    if (limit <= 0 || limit > 200) limit = 50;
    int start = s->count > limit ? s->count - limit : 0;
    size_t o = (size_t)snprintf(out, out_cap, "{\"events\":[");
    int first = 1;
    for (int i = start; i < s->count && o + 700 < out_cap; ++i) {
        const LilaConvEvent *e = &s->events[i];
        if (thread && thread[0] && strcmp(e->thread, thread) != 0) continue;
        char ec[1600];
        jesc(e->content, ec, sizeof(ec));
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"event_id\":\"%s\",\"thread_id\":\"%s\",\"session_id\":\"%s\",\"ts_ms\":%llu,"
            "\"role\":\"%s\",\"content\":\"%s\",\"project\":\"%s\",\"topic\":\"%s\","
            "\"tool\":\"%s\",\"target\":\"%s\",\"status\":\"%s\"}",
            first ? "" : ",", e->id, e->thread, e->session, (unsigned long long)e->ts_ms,
            e->role, ec, e->project, e->topic, e->tool, e->target, e->status);
        first = 0;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

int lila_conv_extract_candidates(const LilaConvStore *s, const char *thread, int max_out,
                                 char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    if (max_out <= 0 || max_out > 8) max_out = 4;
    size_t o = (size_t)snprintf(out, out_cap, "{\"candidates\":[");
    int n = 0;
    for (int i = s->count - 1; i >= 0 && n < max_out; --i) {
        const LilaConvEvent *e = &s->events[i];
        if (thread && thread[0] && strcmp(e->thread, thread) != 0) continue;
        if (strcmp(e->role, "tool") == 0 || strcmp(e->role, "system") == 0) continue;
        if (strlen(e->content) < 20) continue;
        char low[LILA_CONV_CONTENT_CAP];
        size_t k = 0;
        for (; e->content[k] && k + 1 < sizeof(low); ++k) low[k] = (char)tolower((unsigned char)e->content[k]);
        low[k] = '\0';
        const char *kind = NULL;
        if (strstr(low, "decided") || strstr(low, "we will") || strstr(low, "decision:") || strstr(low, "final decision"))
            kind = "decision";
        else if (strstr(low, "prefer") || strstr(low, "always ") || strstr(low, "never ") || strstr(low, "must "))
            kind = "preference";
        else if (strstr(low, "objective") || strstr(low, "next step") || strstr(low, "todo") || strstr(low, "task:"))
            kind = "task";
        else if (strstr(low, "architecture") || strstr(low, "uses ") || strstr(low, "consists of"))
            kind = "fact";
        if (!kind) continue;
        char ec[800];
        jesc(e->content, ec, sizeof(ec));
        if (o + strlen(ec) + 200 >= out_cap) break;
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"kind\":\"%s\",\"source_event\":\"%s\",\"thread_id\":\"%s\",\"snippet\":\"%.700s\"}",
            n ? "," : "", kind, e->id, e->thread, ec);
        n++;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

int lila_conv_history_json(const LilaConvStore *s, const char *thread, int max_turns,
                           char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    const char *th = (thread && thread[0]) ? thread : "main";
    if (max_turns <= 0 || max_turns > 200) max_turns = 100;
    int total = 0;
    for (int i = 0; i < s->count; ++i) {
        const LilaConvEvent *e = &s->events[i];
        if (strcmp(e->thread, th) != 0) continue;
        if (strcmp(e->role, "user") != 0 && strcmp(e->role, "assistant") != 0) continue;
        total++;
    }
    int skip = total > max_turns ? total - max_turns : 0;
    int seen = 0, written = 0;
    size_t o = (size_t)snprintf(out, out_cap, "{\"thread_id\":\"%s\",\"count\":%d,\"turns\":[", th, total < max_turns ? total : max_turns);
    for (int i = 0; i < s->count && o + 700 < out_cap; ++i) {
        const LilaConvEvent *e = &s->events[i];
        if (strcmp(e->thread, th) != 0) continue;
        if (strcmp(e->role, "user") != 0 && strcmp(e->role, "assistant") != 0) continue;
        if (seen++ < skip) continue;
        char ec[1400];
        jesc(e->content, ec, sizeof(ec));
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"role\":\"%s\",\"text\":\"%.1000s\"}",
            written ? "," : "", e->role, ec);
        written++;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

int lila_conv_search_json(const LilaConvStore *s, const char *query, const char *exclude_thread,
                          int max_results, char *out, size_t out_cap) {
    if (!s || !query || !query[0] || !out || out_cap < 64) return -1;
    if (max_results <= 0 || max_results > 10) max_results = 5;
    char toks[10][20];
    int nt = 0;
    toks_from(query, toks, 10, &nt);
    int best[10];
    int best_score[10];
    for (int i = 0; i < 10; ++i) { best[i] = -1; best_score[i] = 0; }
    if (nt > 0) {
        for (int i = 0; i < s->count; ++i) {
            const LilaConvEvent *e = &s->events[i];
            if (strcmp(e->role, "user") != 0 && strcmp(e->role, "assistant") != 0 &&
                strcmp(e->role, "summary") != 0) continue;
            if (exclude_thread && exclude_thread[0] && strcmp(e->thread, exclude_thread) == 0) continue;
            int sc = term_hits_ci(e->content, toks, nt) + term_hits_ci(e->topic, toks, nt) * 2 +
                     term_hits_ci(e->project, toks, nt);
            if (sc <= 0) continue;
            if (e->ts_ms > 0) sc += 1; /* mild recency tie-break for newer events with same overlap */
            for (int b = 0; b < max_results; ++b) {
                if (sc > best_score[b]) {
                    for (int sh = max_results - 1; sh > b; --sh) { best[sh] = best[sh - 1]; best_score[sh] = best_score[sh - 1]; }
                    best[b] = i;
                    best_score[b] = sc;
                    break;
                }
            }
        }
    }
    size_t o = (size_t)snprintf(out, out_cap, "{\"query\":\"%.120s\",\"results\":[", query);
    int written = 0;
    for (int b = 0; b < max_results; ++b) {
        if (best[b] < 0) continue;
        const LilaConvEvent *e = &s->events[best[b]];
        char ec[900];
        jesc(e->content, ec, sizeof(ec));
        size_t snippet_len = strlen(ec);
        if (snippet_len > 300) { ec[300] = '\0'; }
        if (o + strlen(ec) + 300 >= out_cap) break;
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"event_id\":\"%s\",\"thread_id\":\"%s\",\"role\":\"%s\",\"topic\":\"%s\","
            "\"ts_ms\":%llu,\"score\":%d,\"snippet\":\"%s\"}",
            written ? "," : "", e->id, e->thread, e->role, e->topic,
            (unsigned long long)e->ts_ms, best_score[b], ec);
        written++;
    }
    o += (size_t)snprintf(out + o, out_cap - o, "]}");
    return (int)o;
}

int lila_conv_list_chunks(const LilaConvStore *s, const char *thread,
                          LilaConvChunk *out, int max_out) {
    if (!s || !out || max_out <= 0) return 0;
    const char *th = (thread && thread[0]) ? thread : "main";
    int n = 0;
    for (int i = 0; i < s->count; ++i) {
        const LilaConvEvent *e = &s->events[i];
        if (strcmp(e->thread, th) != 0 || !e->topic[0]) continue;
        int idx = -1;
        for (int k = 0; k < n; ++k) {
            if (strcmp(out[k].id, e->topic) == 0) { idx = k; break; }
        }
        if (idx < 0) {
            if (n >= max_out) {
                memmove(&out[0], &out[1], sizeof(LilaConvChunk) * (size_t)(max_out - 1));
                idx = max_out - 1;
            } else {
                idx = n++;
            }
            memset(&out[idx], 0, sizeof(out[idx]));
            csafe(out[idx].id, sizeof(out[idx].id), e->topic);
            csafe(out[idx].kind, sizeof(out[idx].kind), "chat");
            csafe(out[idx].status, sizeof(out[idx].status), "active");
        }
        if (e->ts_ms > out[idx].last_ts_ms) out[idx].last_ts_ms = e->ts_ms;
        if (strcmp(e->role, "summary") == 0) {
            if (e->target[0]) csafe(out[idx].title, sizeof(out[idx].title), e->target);
            if (e->project[0]) csafe(out[idx].kind, sizeof(out[idx].kind), e->project);
            if (e->status[0]) csafe(out[idx].status, sizeof(out[idx].status), e->status);
            if (e->content[0]) csafe(out[idx].summary, sizeof(out[idx].summary), e->content);
        } else if (strcmp(e->role, "user") == 0 || strcmp(e->role, "assistant") == 0) {
            out[idx].turn_count++;
            if (!out[idx].title[0] && strcmp(e->role, "user") == 0) {
                csafe(out[idx].title, sizeof(out[idx].title), e->content);
            }
        }
    }
    return n;
}

int lila_conv_chunks_json(const LilaConvStore *s, const char *thread,
                          char *out, size_t out_cap) {
    if (!s || !out || out_cap < 64) return -1;
    LilaConvChunk chunks[16];
    int n = lila_conv_list_chunks(s, thread, chunks, 16);
    size_t o = (size_t)snprintf(out, out_cap, "{\"thread\":\"%s\",\"chunks\":[",
                                (thread && thread[0]) ? thread : "main");
    for (int i = 0; i < n && o + 256 < out_cap; ++i) {
        char et[256], es[384];
        jesc(chunks[i].title, et, sizeof(et));
        jesc(chunks[i].summary, es, sizeof(es));
        o += (size_t)snprintf(out + o, out_cap - o,
            "%s{\"id\":\"%s\",\"title\":\"%s\",\"kind\":\"%s\",\"status\":\"%s\","
            "\"turns\":%d,\"last_ts_ms\":%llu,\"summary\":\"%s\"}",
            i ? "," : "", chunks[i].id, et, chunks[i].kind, chunks[i].status,
            chunks[i].turn_count, (unsigned long long)chunks[i].last_ts_ms, es);
    }
    o += (size_t)snprintf(out + o, out_cap - o, "],\"count\":%d}", n);
    return (int)o;
}

int lila_conv_upsert_chunk_summary(LilaConvStore *s, const char *thread, const char *session,
                                   const char *chunk_id, const char *title,
                                   const char *kind, const char *status, const char *summary) {
    if (!s || !chunk_id || !chunk_id[0]) return -1;
    return lila_conv_append(s, thread, session, "summary",
                            summary ? summary : "",
                            (kind && kind[0]) ? kind : "chat",
                            chunk_id, "", (title && title[0]) ? title : chunk_id,
                            (status && status[0]) ? status : "active", 0, NULL);
}
