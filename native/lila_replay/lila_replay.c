/*
 * lila_replay.c — real trajectory replay / observer analysis (stdio only)
 */
#include "lila_replay.h"
#include "../lila_harness/lila_ledger.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RL_MAX_CLUSTERS 24

typedef struct {
    char key[160];
    int  count;
    char evidence[768];
} RlCluster;

static void rsafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static int jget_s(const char *json, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = '\0';
    char pat[64];
    if (snprintf(pat, sizeof(pat), "\"%s\":\"", key) >= (int)sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        if (*p == '\\' && p[1]) ++p;
        out[i++] = *p++;
    }
    out[i] = '\0';
    return 1;
}

static long long jget_ll(const char *json, const char *key, long long def) {
    char pat[64];
    if (snprintf(pat, sizeof(pat), "\"%s\":", key) >= (int)sizeof(pat)) return def;
    const char *p = strstr(json, pat);
    if (!p) return def;
    p += strlen(pat);
    while (*p == ' ') ++p;
    if (*p == '"') ++p;
    if (!(*p == '-' || isdigit((unsigned char)*p))) return def;
    return strtoll(p, NULL, 10);
}

static int jget_bool(const char *json, const char *key, int def) {
    char pat[64];
    if (snprintf(pat, sizeof(pat), "\"%s\":", key) >= (int)sizeof(pat)) return def;
    const char *p = strstr(json, pat);
    if (!p) return def;
    p += strlen(pat);
    while (*p == ' ') ++p;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def;
}

static int safe_comp(const char *tool, char *out, size_t cap) {
    size_t o = 0;
    for (const char *p = tool; p && *p && o + 1 < cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '_' || c == '-' || c == '.') out[o++] = (char)c;
        else out[o++] = '_';
    }
    out[o] = '\0';
    return o > 0 ? 0 : -1;
}

typedef struct {
    char name[64];
    int  count;
    char evidence[768];
} RlTool;

static void add_tool(RlTool *tools, int *nt, const char *tool, const char *ev) {
    if (!tool || !tool[0]) return;
    for (int i = 0; i < *nt; ++i) {
        if (strcmp(tools[i].name, tool) == 0) {
            tools[i].count++;
            if (ev && ev[0] && strlen(tools[i].evidence) + strlen(ev) + 2 < sizeof(tools[i].evidence)) {
                strcat(tools[i].evidence, ",");
                strcat(tools[i].evidence, ev);
            }
            return;
        }
    }
    if (*nt >= RL_MAX_CLUSTERS) return;
    RlTool *t = &tools[(*nt)++];
    memset(t, 0, sizeof(*t));
    rsafe(t->name, sizeof(t->name), tool);
    t->count = 1;
    rsafe(t->evidence, sizeof(t->evidence), ev ? ev : "");
}

static void add_cluster(RlCluster *cl, int *n, const char *tool, const char *status, const char *ev) {
    char key[160];
    snprintf(key, sizeof(key), "%s:%s", tool && tool[0] ? tool : "unknown", status && status[0] ? status : "error");
    for (int i = 0; i < *n; ++i) {
        if (strcmp(cl[i].key, key) == 0) {
            cl[i].count++;
            if (ev && ev[0] && strlen(cl[i].evidence) + strlen(ev) + 2 < sizeof(cl[i].evidence)) {
                strcat(cl[i].evidence, ",");
                strcat(cl[i].evidence, ev);
            }
            return;
        }
    }
    if (*n >= RL_MAX_CLUSTERS) return;
    RlCluster *c = &cl[(*n)++];
    memset(c, 0, sizeof(*c));
    rsafe(c->key, sizeof(c->key), key);
    c->count = 1;
    rsafe(c->evidence, sizeof(c->evidence), ev ? ev : "");
}

static int parse_ledger_line(const char *line, LilaLedgerEntry *e, const char *prev) {
    memset(e, 0, sizeof(*e));
    e->seq = (uint64_t)jget_ll(line, "seq", 0);
    e->ts_ms = (uint64_t)jget_ll(line, "ts_ms", 0);
    (void)jget_s(line, "run_id", e->run_id, sizeof(e->run_id));
    e->step = (unsigned)jget_ll(line, "step", 0);
    (void)jget_s(line, "tool", e->tool, sizeof(e->tool));
    (void)jget_s(line, "verdict", e->verdict, sizeof(e->verdict));
    (void)jget_s(line, "source", e->source, sizeof(e->source));
    (void)jget_s(line, "evidence", e->evidence, sizeof(e->evidence));
    (void)jget_s(line, "prev_hash", e->prev_hash, sizeof(e->prev_hash));
    (void)jget_s(line, "hash", e->hash, sizeof(e->hash));
    if (!e->prev_hash[0]) rsafe(e->prev_hash, sizeof(e->prev_hash), prev ? prev : "GENESIS");
    return e->hash[0] ? 0 : -1;
}

int lila_replay_classify_trace_line(const char *line, char *out_tool, size_t tool_cap,
                                    char *out_status, size_t status_cap, int *out_verified) {
    if (!line || line[0] != '{') return -1;
    char tool[64] = {0}, status[24] = {0};
    if (!jget_s(line, "tool", tool, sizeof(tool)) || !tool[0]) return -1;
    (void)jget_s(line, "status", status, sizeof(status));
    int verified = jget_bool(line, "verified", 0);
    if (out_tool) rsafe(out_tool, tool_cap, tool);
    if (out_status) rsafe(out_status, status_cap, status);
    if (out_verified) *out_verified = verified;
    if (strcmp(status, "ok") != 0) return 2;
    return verified ? 0 : 1;
}

int lila_replay_analyze(const char *runs_dir, LilaReplaySummary *out) {
    if (!runs_dir || !runs_dir[0] || !out) return -1;
    memset(out, 0, sizeof(*out));
    char path[900];
    RlCluster clusters[RL_MAX_CLUSTERS];
    int ncl = 0;
    memset(clusters, 0, sizeof(clusters));
    RlTool tools[RL_MAX_CLUSTERS];
    int ntools = 0;
    memset(tools, 0, sizeof(tools));

    /* --- ledger.jsonl: verify hash chain from disk --- */
    snprintf(path, sizeof(path), "%s/ledger.jsonl", runs_dir);
    FILE *f = fopen(path, "rb");
    if (f) {
        char line[4096];
        char prev[LILA_LEDGER_HASH_CAP];
        rsafe(prev, sizeof(prev), "GENESIS");
        while (fgets(line, sizeof(line), f)) {
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0) continue;
            LilaLedgerEntry e;
            int prc = parse_ledger_line(line, &e, prev);
            out->ledger_entries++;
            if (prc != 0) {
                if (!out->ledger_bad_seq) out->ledger_bad_seq = out->ledger_entries;
                continue;
            }
            /* Continuity check across lines; the ledger engine's loader below
               is the authoritative full hash-chain verification. A seq==1 line
               with no/GENESIS prev_hash starts a new chain segment (new process). */
            int has_ph = jget_s(line, "prev_hash", e.prev_hash, sizeof(e.prev_hash));
            if (e.seq == 1 && (!has_ph || strcmp(e.prev_hash, "GENESIS") == 0)) {
                rsafe(prev, sizeof(prev), "GENESIS");
                rsafe(e.prev_hash, sizeof(e.prev_hash), "GENESIS");
            } else if (!has_ph || !e.prev_hash[0]) {
                rsafe(e.prev_hash, sizeof(e.prev_hash), prev);
            }
            if (strcmp(e.prev_hash, prev) != 0 && !out->ledger_bad_seq)
                out->ledger_bad_seq = out->ledger_entries;
            rsafe(prev, sizeof(prev), e.hash);
            out->ledger_chain_ok = 0; /* set by loader */
            if (strcmp(e.verdict, "verified") == 0) out->ledger_by_verdict_verified++;
            else if (strcmp(e.verdict, "unverified") == 0) out->ledger_by_verdict_unverified++;
            else if (strcmp(e.verdict, "contradicted") == 0) out->ledger_by_verdict_contradicted++;
            if (strcmp(e.verdict, "verified") != 0) {
                char ev[96];
                snprintf(ev, sizeof(ev), "ledger:%llu", (unsigned long long)e.seq);
                add_tool(tools, &ntools, e.tool, ev);
                add_cluster(clusters, &ncl, e.tool, e.verdict[0] ? e.verdict : "unverified", ev);
            }
        }
        fclose(f);
        /* Trust the engine's loader verdict as the authoritative chain result. */
        {
            LilaLedger led;
            lila_ledger_init(&led);
            int bad = 0;
            if (lila_ledger_load_file(&led, path, &bad) == 0) {
                out->ledger_chain_ok = 1;
                out->ledger_bad_seq = 0;
            } else {
                out->ledger_chain_ok = 0;
                out->ledger_bad_seq = bad;
            }
        }
    } else {
        out->ledger_chain_ok = 1;
    }

    /* --- traces.jsonl --- */
    snprintf(path, sizeof(path), "%s/traces.jsonl", runs_dir);
    f = fopen(path, "rb");
    if (f) {
        char line[2048];
        int run_count = 0;
        char runs[64][32];
        while (fgets(line, sizeof(line), f)) {
            if (line[0] != '{') continue;
            char tool[64] = {0}, status[24] = {0}, run_id[32] = {0};
            if (!jget_s(line, "tool", tool, sizeof(tool)) || !tool[0]) continue;
            (void)jget_s(line, "status", status, sizeof(status));
            (void)jget_s(line, "run_id", run_id, sizeof(run_id));
            int verified = jget_bool(line, "verified", 0);
            long long seq = jget_ll(line, "seq", 0);
            out->trace_entries++;
            if (strcmp(status, "ok") == 0) out->trace_ok++;
            else if (strcmp(status, "denied") == 0) out->trace_denied++;
            else if (strcmp(status, "approval_pending") == 0) out->trace_approval_pending++;
            else out->trace_error++;
            if (verified) out->trace_verified++;
            char ev[96];
            snprintf(ev, sizeof(ev), "trace:%s:%lld", run_id[0] ? run_id : "run", seq);
            if (strcmp(status, "ok") != 0 || !verified) {
                add_tool(tools, &ntools, tool, ev);
                add_cluster(clusters, &ncl, tool, strcmp(status, "ok") == 0 ? "unverified" : status, ev);
            }
            if (run_id[0] && run_count < 64) {
                int seen = 0;
                for (int i = 0; i < run_count; ++i) {
                    if (strcmp(runs[i], run_id) == 0) { seen = 1; break; }
                }
                if (!seen) rsafe(runs[run_count++], sizeof(runs[0]), run_id);
            }
        }
        fclose(f);
        out->runs_seen = run_count;
    }

    /* --- blue_knight.jsonl (6-clock timing records) --- */
    snprintf(path, sizeof(path), "%s/blue_knight.jsonl", runs_dir);
    f = fopen(path, "rb");
    if (f) {
        char line[1024];
        while (fgets(line, sizeof(line), f)) {
            if (line[0] != '{') continue;
            out->clocks_entries++;
            if (!jget_bool(line, "ok", 1)) out->clocks_failed++;
        }
        fclose(f);
    }

    /* pick top tool failure and top cluster */
    int best = -1;
    for (int i = 0; i < ntools; ++i) {
        if (best < 0 || tools[i].count > tools[best].count) best = i;
    }
    if (best >= 0) {
        rsafe(out->top_tool, sizeof(out->top_tool), tools[best].name);
        out->top_tool_failures = tools[best].count;
    }
    best = -1;
    for (int i = 0; i < ncl; ++i) {
        if (best < 0 || clusters[i].count > clusters[best].count) best = i;
    }
    if (best >= 0) {
        rsafe(out->top_cluster, sizeof(out->top_cluster), clusters[best].key);
        out->top_cluster_count = clusters[best].count;
        rsafe(out->top_evidence, sizeof(out->top_evidence), clusters[best].evidence);
        const char *colon = strchr(clusters[best].key, ':');
        char tool_only[64];
        size_t tl = colon ? (size_t)(colon - clusters[best].key) : strlen(clusters[best].key);
        if (tl >= sizeof(tool_only)) tl = sizeof(tool_only) - 1;
        memcpy(tool_only, clusters[best].key, tl);
        tool_only[tl] = '\0';
        char comp[96];
        snprintf(comp, sizeof(comp), "tool.%.40s", tool_only);
        if (safe_comp(comp, out->top_component, sizeof(out->top_component)) != 0)
            rsafe(out->top_component, sizeof(out->top_component), "harness.recovery");
    }
    return 0;
}

int lila_replay_summary_json(const char *runs_dir, char *out, size_t cap) {
    if (!out || cap < 256) return -1;
    LilaReplaySummary s;
    if (lila_replay_analyze(runs_dir, &s) != 0) return -1;
    char ecomp[128];
    rsafe(ecomp, sizeof(ecomp), s.top_evidence);
    int n = snprintf(out, cap,
        "{\"runs_dir\":\"%s\",\"ledger\":{\"entries\":%d,\"chain_ok\":%s,\"bad_seq\":%d,"
        "\"verified\":%d,\"unverified\":%d,\"contradicted\":%d},"
        "\"traces\":{\"entries\":%d,\"ok\":%d,\"error\":%d,\"denied\":%d,\"approval_pending\":%d,\"verified\":%d},"
        "\"clocks\":{\"entries\":%d,\"failed\":%d},\"runs_seen\":%d,"
        "\"top_tool\":\"%s\",\"top_tool_failures\":%d,\"top_cluster\":\"%s\",\"top_cluster_count\":%d,"
        "\"top_component\":\"%s\",\"top_evidence\":\"%s\"}",
        runs_dir, s.ledger_entries, s.ledger_chain_ok ? "true" : "false", s.ledger_bad_seq,
        s.ledger_by_verdict_verified, s.ledger_by_verdict_unverified, s.ledger_by_verdict_contradicted,
        s.trace_entries, s.trace_ok, s.trace_error, s.trace_denied, s.trace_approval_pending, s.trace_verified,
        s.clocks_entries, s.clocks_failed, s.runs_seen, s.top_tool, s.top_tool_failures,
        s.top_cluster, s.top_cluster_count, s.top_component, ecomp);
    return (n > 0 && (size_t)n < cap) ? n : -1;
}

int lila_replay_regression_check(const char *runs_dir, int recent_window,
                                 double threshold_delta, LilaRegressionReport *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!runs_dir || !runs_dir[0]) return -1;
    if (recent_window <= 0) recent_window = 20;
    if (recent_window > 512) recent_window = 512;
    if (threshold_delta <= 0.0) threshold_delta = 0.15;

    char tpath[640];
    snprintf(tpath, sizeof(tpath), "%s/traces.jsonl", runs_dir);
    FILE *f = fopen(tpath, "rb");
    if (!f) return 0;

    int flags[2048];
    int n = 0;
    char line[2048];
    while (fgets(line, sizeof(line), f)) {
        if (!line[0] || line[0] == '\n') continue;
        char st[32] = {0};
        if (!jget_s(line, "status", st, sizeof(st))) continue;
        int failed = (strcmp(st, "error") == 0 || strcmp(st, "denied") == 0) ? 1 : 0;
        if (n < 2048) flags[n++] = failed;
        else {
            memmove(flags, flags + 1, sizeof(flags[0]) * 2047);
            flags[2047] = failed;
        }
    }
    fclose(f);

    if (n <= recent_window) {
        out->recent_total = n;
        for (int i = 0; i < n; ++i) out->recent_failed += flags[i];
    } else {
        int split = n - recent_window;
        out->baseline_total = split;
        for (int i = 0; i < split; ++i) out->baseline_failed += flags[i];
        out->recent_total = recent_window;
        for (int i = split; i < n; ++i) out->recent_failed += flags[i];
    }
    out->baseline_fail_rate = out->baseline_total > 0
        ? (double)out->baseline_failed / (double)out->baseline_total : 0.0;
    out->recent_fail_rate = out->recent_total > 0
        ? (double)out->recent_failed / (double)out->recent_total : 0.0;
    out->delta = out->recent_fail_rate - out->baseline_fail_rate;
    out->regression_detected = (out->baseline_total >= 4 && out->recent_total >= 4 &&
                                out->delta >= threshold_delta) ? 1 : 0;
    return 0;
}

int lila_replay_regression_json(const char *runs_dir, int recent_window,
                                double threshold_delta, char *out, size_t cap) {
    if (!out || cap < 128) return -1;
    LilaRegressionReport r;
    if (lila_replay_regression_check(runs_dir, recent_window, threshold_delta, &r) != 0) return -1;
    int n = snprintf(out, cap,
        "{\"baseline_total\":%d,\"baseline_failed\":%d,\"baseline_fail_rate\":%.3f,"
        "\"recent_total\":%d,\"recent_failed\":%d,\"recent_fail_rate\":%.3f,"
        "\"delta\":%.3f,\"regression_detected\":%s}",
        r.baseline_total, r.baseline_failed, r.baseline_fail_rate,
        r.recent_total, r.recent_failed, r.recent_fail_rate,
        r.delta, r.regression_detected ? "true" : "false");
    return (n > 0 && (size_t)n < cap) ? n : -1;
}
