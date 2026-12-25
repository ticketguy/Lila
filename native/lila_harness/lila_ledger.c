/*
 * lila_ledger.c — hash-chained verifier ledger
 */
#include "lila_ledger.h"
#include "../lila_runtime/rt_sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void lsafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static void compute_hash(const LilaLedgerEntry *e, char out[LILA_LEDGER_HASH_CAP]) {
    char buf[1024];
    snprintf(buf, sizeof(buf), "%llu|%llu|%s|%u|%s|%s|%s|%s|%s",
             (unsigned long long)e->seq, (unsigned long long)e->ts_ms, e->run_id, e->step,
             e->tool, e->verdict, e->source, e->evidence, e->prev_hash);
    rt_sha256_hex(buf, strlen(buf), out);
}

void lila_ledger_init(LilaLedger *l) {
    if (l) memset(l, 0, sizeof(*l));
}

uint64_t lila_ledger_append(LilaLedger *l, const char *run_id, unsigned step,
                            const char *tool, const char *verdict, const char *source,
                            const char *evidence, uint64_t now_ms) {
    if (!l || !tool || !tool[0]) return 0;
    if (l->count >= LILA_LEDGER_MAX) {
        memmove(&l->entries[0], &l->entries[1], sizeof(LilaLedgerEntry) * (LILA_LEDGER_MAX - 1));
        l->count = LILA_LEDGER_MAX - 1;
    }
    LilaLedgerEntry *e = &l->entries[l->count];
    memset(e, 0, sizeof(*e));
    e->seq = ++l->seq;
    e->ts_ms = now_ms;
    lsafe(e->run_id, sizeof(e->run_id), run_id ? run_id : "");
    e->step = step;
    lsafe(e->tool, sizeof(e->tool), tool);
    lsafe(e->verdict, sizeof(e->verdict), (verdict && verdict[0]) ? verdict : "unverified");
    lsafe(e->source, sizeof(e->source), (source && source[0]) ? source : "harness");
    lsafe(e->evidence, sizeof(e->evidence), evidence ? evidence : "");
    lsafe(e->prev_hash, sizeof(e->prev_hash), l->head_hash[0] ? l->head_hash : "GENESIS");
    compute_hash(e, e->hash);
    lsafe(l->head_hash, sizeof(l->head_hash), e->hash);
    l->count++;
    return e->seq;
}

uint64_t lila_ledger_append_file(LilaLedger *l, const char *path, const char *run_id, unsigned step,
                                 const char *tool, const char *verdict, const char *source,
                                 const char *evidence, uint64_t now_ms) {
    uint64_t seq = lila_ledger_append(l, run_id, step, tool, verdict, source, evidence, now_ms);
    if (seq == 0 || !path || !path[0] || l->count <= 0) return seq;
    const LilaLedgerEntry *e = &l->entries[l->count - 1];
    FILE *f = fopen(path, "ab");
    if (f) {
        fprintf(f, "{\"seq\":%llu,\"ts_ms\":%llu,\"run_id\":\"%s\",\"step\":%u,\"tool\":\"%s\","
                   "\"verdict\":\"%s\",\"source\":\"%s\",\"evidence\":\"%s\",\"prev_hash\":\"%s\",\"hash\":\"%s\"}\n",
                (unsigned long long)e->seq, (unsigned long long)e->ts_ms, e->run_id, e->step,
                e->tool, e->verdict, e->source, e->evidence, e->prev_hash, e->hash);
        fclose(f);
    }
    return seq;
}

int lila_ledger_verify_chain(const LilaLedger *l) {
    if (!l) return -1;
    char prev[LILA_LEDGER_HASH_CAP];
    lsafe(prev, sizeof(prev), "GENESIS");
    for (int i = 0; i < l->count; ++i) {
        const LilaLedgerEntry *e = &l->entries[i];
        if (strcmp(e->prev_hash, prev) != 0) return i + 1;
        char h[LILA_LEDGER_HASH_CAP];
        compute_hash(e, h);
        if (strcmp(h, e->hash) != 0) return i + 1;
        lsafe(prev, sizeof(prev), e->hash);
    }
    return 0;
}

static int lj_get_str(const char *line, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = '\0';
    char pat[48];
    if (snprintf(pat, sizeof(pat), "\"%s\":\"", key) >= (int)sizeof(pat)) return 0;
    const char *p = strstr(line, pat);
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

static long long lj_get_ll(const char *line, const char *key, long long def) {
    char pat[48];
    if (snprintf(pat, sizeof(pat), "\"%s\":", key) >= (int)sizeof(pat)) return def;
    const char *p = strstr(line, pat);
    if (!p) return def;
    p += strlen(pat);
    while (*p == ' ') ++p;
    if (*p == '"') ++p;
    if (!(*p == '-' || (*p >= '0' && *p <= '9'))) return def;
    return strtoll(p, NULL, 10);
}

int lila_ledger_load_file(LilaLedger *l, const char *path, int *out_bad_seq) {
    if (out_bad_seq) *out_bad_seq = 0;
    if (!l || !path || !path[0]) return -1;
    lila_ledger_init(l);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[4096];
    int line_no = 0, bad = 0;
    char prev[LILA_LEDGER_HASH_CAP];
    lsafe(prev, sizeof(prev), "GENESIS");
    while (fgets(line, sizeof(line), f)) {
        size_t ll = strlen(line);
        while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
        if (ll == 0) continue;
        line_no++;
        LilaLedgerEntry e;
        memset(&e, 0, sizeof(e));
        e.seq = (uint64_t)lj_get_ll(line, "seq", 0);
        e.ts_ms = (uint64_t)lj_get_ll(line, "ts_ms", 0);
        (void)lj_get_str(line, "run_id", e.run_id, sizeof(e.run_id));
        e.step = (unsigned)lj_get_ll(line, "step", 0);
        (void)lj_get_str(line, "tool", e.tool, sizeof(e.tool));
        (void)lj_get_str(line, "verdict", e.verdict, sizeof(e.verdict));
        (void)lj_get_str(line, "source", e.source, sizeof(e.source));
        (void)lj_get_str(line, "evidence", e.evidence, sizeof(e.evidence));
        int has_prev = lj_get_str(line, "prev_hash", e.prev_hash, sizeof(e.prev_hash));
        (void)lj_get_str(line, "hash", e.hash, sizeof(e.hash));
        if (e.seq == 1 && (!has_prev || strcmp(e.prev_hash, "GENESIS") == 0)) {
            /* New chain segment: a new process started its own chain in this file. */
            lsafe(prev, sizeof(prev), "GENESIS");
            lsafe(e.prev_hash, sizeof(e.prev_hash), "GENESIS");
        } else if (!has_prev || !e.prev_hash[0]) {
            lsafe(e.prev_hash, sizeof(e.prev_hash), prev);
        }
        if (!e.tool[0] || !e.hash[0]) { if (!bad) bad = line_no; break; }
        if (strcmp(e.prev_hash, prev) != 0) { if (!bad) bad = line_no; break; }
        char expect[LILA_LEDGER_HASH_CAP];
        compute_hash(&e, expect);
        if (strcmp(expect, e.hash) != 0) { if (!bad) bad = line_no; break; }
        if (l->count < LILA_LEDGER_MAX) l->entries[l->count++] = e;
        l->seq = e.seq;
        lsafe(l->head_hash, sizeof(l->head_hash), e.hash);
        lsafe(prev, sizeof(prev), e.hash);
    }
    fclose(f);
    if (bad) {
        if (out_bad_seq) *out_bad_seq = bad;
        return 1;
    }
    return 0;
}

int lila_ledger_verify_file(const char *path, int *out_bad_seq) {
    LilaLedger tmp;
    return lila_ledger_load_file(&tmp, path, out_bad_seq);
}

int lila_ledger_count_verdict(const LilaLedger *l, const char *verdict) {
    if (!l) return 0;
    int n = 0;
    for (int i = 0; i < l->count; ++i) {
        if (!verdict || !verdict[0] || strcmp(l->entries[i].verdict, verdict) == 0) n++;
    }
    return n;
}

int lila_ledger_json(const LilaLedger *l, const char *run_id_filter,
                     const char *verdict_filter, char *out, size_t cap) {
    if (!l || !out || cap < 64) return -1;
    int matched = 0;
    for (int i = 0; i < l->count; ++i) {
        const LilaLedgerEntry *e = &l->entries[i];
        if (run_id_filter && run_id_filter[0] && strcmp(e->run_id, run_id_filter) != 0) continue;
        if (verdict_filter && verdict_filter[0] && strcmp(e->verdict, verdict_filter) != 0) continue;
        matched++;
    }
    size_t o = (size_t)snprintf(out, cap, "{\"count\":%d,\"total\":%d,\"chain_ok\":%s,\"entries\":[",
                                matched, l->count, lila_ledger_verify_chain(l) == 0 ? "true" : "false");
    int first = 1;
    for (int i = 0; i < l->count && o + 520 < cap; ++i) {
        const LilaLedgerEntry *e = &l->entries[i];
        if (run_id_filter && run_id_filter[0] && strcmp(e->run_id, run_id_filter) != 0) continue;
        if (verdict_filter && verdict_filter[0] && strcmp(e->verdict, verdict_filter) != 0) continue;
        o += (size_t)snprintf(out + o, cap - o,
            "%s{\"seq\":%llu,\"ts_ms\":%llu,\"run_id\":\"%s\",\"step\":%u,\"tool\":\"%s\","
            "\"verdict\":\"%s\",\"source\":\"%s\",\"evidence\":\"%s\",\"hash\":\"%s\"}",
            first ? "" : ",", (unsigned long long)e->seq, (unsigned long long)e->ts_ms,
            e->run_id, e->step, e->tool, e->verdict, e->source, e->evidence, e->hash);
        first = 0;
    }
    o += (size_t)snprintf(out + o, cap - o, "]}");
    return (int)o;
}
