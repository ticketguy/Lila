/*
 * lila_tokens.c — signed, per-principal capability token store (pure C11)
 */
#include "lila_tokens.h"
#include "../lila_runtime/rt_sha256.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void tsafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static const char *principal_or_default(const char *p) {
    return (p && p[0]) ? p : "owner";
}

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void bytes_to_hex(const uint8_t *in, size_t n, char *out) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        out[i * 2] = hx[(in[i] >> 4) & 0x0F];
        out[i * 2 + 1] = hx[in[i] & 0x0F];
    }
    out[n * 2] = '\0';
}

static int hex_to_bytes(const char *hex, uint8_t *out, size_t n) {
    if (!hex || strlen(hex) != n * 2) return -1;
    for (size_t i = 0; i < n; ++i) {
        int hi = hexval((unsigned char)hex[i * 2]);
        int lo = hexval((unsigned char)hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

/* HMAC-SHA256 using the shared rt_sha256 primitive. */
static void token_hmac(const uint8_t key[32], const char *msg, size_t mlen, uint8_t out[32]) {
    uint8_t k[64];
    memset(k, 0, sizeof(k));
    memcpy(k, key, 32);
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = (uint8_t)(k[i] ^ 0x36);
        opad[i] = (uint8_t)(k[i] ^ 0x5c);
    }
    size_t ilen = 64 + mlen;
    uint8_t *inner = (uint8_t *)malloc(ilen);
    if (!inner) { memset(out, 0, 32); return; }
    memcpy(inner, ipad, 64);
    memcpy(inner + 64, msg, mlen);
    uint8_t ih[32];
    rt_sha256(inner, ilen, ih);
    free(inner);
    uint8_t outer[64 + 32];
    memcpy(outer, opad, 64);
    memcpy(outer + 64, ih, 32);
    rt_sha256(outer, sizeof(outer), out);
}

static void token_canon(const LilaCapToken *t, char *out, size_t cap) {
    snprintf(out, cap, "%s|%s|%s|%s|%s|%llu|%llu|%d|%d",
             t->id, t->principal, t->tool, t->target, t->note,
             (unsigned long long)t->issued_ms, (unsigned long long)t->expires_ms,
             t->max_uses, t->uses);
}

static void token_sign(const LilaTokenStore *s, LilaCapToken *t) {
    char canon[512];
    token_canon(t, canon, sizeof(canon));
    uint8_t mac[32];
    token_hmac(s->secret, canon, strlen(canon), mac);
    bytes_to_hex(mac, 32, t->sig);
}

void lila_tokens_init(LilaTokenStore *s) {
    if (s) memset(s, 0, sizeof(*s));
}

void lila_tokens_set_secret(LilaTokenStore *s, const uint8_t secret[32]) {
    if (!s || !secret) return;
    memcpy(s->secret, secret, 32);
    s->has_secret = 1;
}

int lila_tokens_set_secret_hex(LilaTokenStore *s, const char *hex) {
    uint8_t b[32];
    if (!s || hex_to_bytes(hex, b, 32) != 0) return -1;
    lila_tokens_set_secret(s, b);
    return 0;
}

int lila_tokens_export_secret_hex(const LilaTokenStore *s, char out[LILA_TOKEN_SECRET_CAP]) {
    if (!s || !out) return -1;
    bytes_to_hex(s->secret, 32, out);
    return 0;
}

int lila_tokens_verify_token(const LilaTokenStore *s, const LilaCapToken *t) {
    if (!s || !t) return 0;
    char canon[512];
    token_canon(t, canon, sizeof(canon));
    uint8_t mac[32];
    token_hmac(s->secret, canon, strlen(canon), mac);
    char expect[LILA_TOKEN_SIG_CAP];
    bytes_to_hex(mac, 32, expect);
    uint8_t diff = 0;
    size_t el = strlen(expect), sl = strlen(t->sig);
    if (el != sl) return 0;
    for (size_t i = 0; i < el; ++i) diff |= (uint8_t)(expect[i] ^ t->sig[i]);
    return diff == 0;
}

static int token_expired(const LilaCapToken *t, uint64_t now) {
    return (t->expires_ms && now >= t->expires_ms);
}

static void reap(LilaTokenStore *s, uint64_t now) {
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        LilaCapToken *t = &s->toks[i];
        if (!t->used) continue;
        if (token_expired(t, now) || (t->max_uses > 0 && t->uses >= t->max_uses)) t->used = 0;
    }
}

int lila_tokens_issue_for(LilaTokenStore *s, const char *principal, const char *tool,
                          const char *target, const char *note, uint64_t ttl_ms, int max_uses,
                          uint64_t now_ms, char out_id[LILA_TOKEN_ID_CAP]) {
    if (!s || !tool || !tool[0]) return -1;
    reap(s, now_ms);
    int slot = -1;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        if (!s->toks[i].used) { slot = i; break; }
    }
    if (slot < 0) return -2;
    LilaCapToken *t = &s->toks[slot];
    memset(t, 0, sizeof(*t));
    t->used = 1;
    s->seq++;
    snprintf(t->id, sizeof(t->id), "tok_%08x", (unsigned)s->seq);
    tsafe(t->principal, sizeof(t->principal), principal_or_default(principal));
    tsafe(t->tool, sizeof(t->tool), tool);
    tsafe(t->target, sizeof(t->target), (target && target[0]) ? target : "*");
    tsafe(t->note, sizeof(t->note), note ? note : "");
    t->issued_ms = now_ms;
    t->expires_ms = ttl_ms > 0 ? now_ms + ttl_ms : 0;
    t->max_uses = max_uses;
    t->uses = 0;
    token_sign(s, t);
    if (out_id) tsafe(out_id, LILA_TOKEN_ID_CAP, t->id);
    return 0;
}

int lila_tokens_issue(LilaTokenStore *s, const char *tool, const char *target,
                      const char *note, uint64_t ttl_ms, int max_uses,
                      uint64_t now_ms, char out_id[LILA_TOKEN_ID_CAP]) {
    return lila_tokens_issue_for(s, "owner", tool, target, note, ttl_ms, max_uses, now_ms, out_id);
}

static int target_matches(const char *pattern, const char *target) {
    if (!pattern || !pattern[0] || strcmp(pattern, "*") == 0) return 1;
    if (!target) target = "";
    size_t pl = strlen(pattern);
    if (pattern[pl - 1] == '*') {
        return strncmp(pattern, target, pl - 1) == 0;
    }
    return strcmp(pattern, target) == 0;
}

int lila_tokens_check_and_consume_for(LilaTokenStore *s, const char *principal,
                                      const char *tool, const char *target,
                                      uint64_t now_ms, char out_reason[32]) {
    if (out_reason) out_reason[0] = '\0';
    if (!s || !tool || !tool[0]) return 0;
    reap(s, now_ms);
    const char *who = principal_or_default(principal);
    int saw_principal_mismatch = 0, saw_bad_sig = 0, saw_expired = 0;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        LilaCapToken *t = &s->toks[i];
        if (!t->used) continue;
        int tool_ok = (strcmp(t->tool, "*") == 0 || strcmp(t->tool, tool) == 0);
        if (!tool_ok || !target_matches(t->target, target)) continue;
        if (!lila_tokens_verify_token(s, t)) { saw_bad_sig = 1; continue; }
        if (strcmp(t->principal, who) != 0) { saw_principal_mismatch = 1; continue; }
        if (token_expired(t, now_ms)) { saw_expired = 1; continue; }
        t->uses++;
        token_sign(s, t);
        if (t->max_uses > 0 && t->uses >= t->max_uses) t->used = 0;
        return 1;
    }
    if (out_reason) {
        if (saw_bad_sig) tsafe(out_reason, 32, "bad_signature");
        else if (saw_principal_mismatch) tsafe(out_reason, 32, "principal_mismatch");
        else if (saw_expired) tsafe(out_reason, 32, "expired");
        else tsafe(out_reason, 32, "none");
    }
    return 0;
}

int lila_tokens_check_and_consume(LilaTokenStore *s, const char *tool, const char *target,
                                  uint64_t now_ms) {
    return lila_tokens_check_and_consume_for(s, "owner", tool, target, now_ms, NULL);
}

int lila_tokens_revoke_for(LilaTokenStore *s, const char *principal, const char *id) {
    if (!s) return 0;
    int n = 0;
    const char *who = (principal && principal[0]) ? principal : NULL;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        LilaCapToken *t = &s->toks[i];
        if (!t->used) continue;
        if (who && strcmp(t->principal, who) != 0) continue;
        if (!id || strcmp(id, "all") == 0 || strcmp(t->id, id) == 0) {
            t->used = 0;
            n++;
        }
    }
    return n;
}

int lila_tokens_revoke(LilaTokenStore *s, const char *id) {
    return lila_tokens_revoke_for(s, NULL, id);
}

int lila_tokens_count_active_for(const LilaTokenStore *s, const char *principal, uint64_t now_ms) {
    if (!s) return 0;
    const char *who = (principal && principal[0]) ? principal : NULL;
    int n = 0;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        const LilaCapToken *t = &s->toks[i];
        if (!t->used || token_expired(t, now_ms) || (t->max_uses > 0 && t->uses >= t->max_uses)) continue;
        if (!lila_tokens_verify_token(s, t)) continue;
        if (who && strcmp(t->principal, who) != 0) continue;
        n++;
    }
    return n;
}

int lila_tokens_count_active(const LilaTokenStore *s, uint64_t now_ms) {
    return lila_tokens_count_active_for(s, NULL, now_ms);
}

static void sanitize_field(const char *in, char *out, size_t cap) {
    size_t o = 0;
    if (in) {
        for (const char *p = in; *p && o + 1 < cap; ++p) {
            unsigned char c = (unsigned char)*p;
            out[o++] = (c == '\t' || c == '\n' || c == '\r') ? ' ' : (char)c;
        }
    }
    out[o] = '\0';
}

int lila_tokens_save(const LilaTokenStore *s, const char *path) {
    if (!s || !path || !path[0]) return -1;
    /* Re-sign all active tokens so counter changes are covered. */
    LilaTokenStore copy = *s;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        if (copy.toks[i].used) token_sign(&copy, &copy.toks[i]);
    }
    char tmp[600];
    if (snprintf(tmp, sizeof(tmp), "%.560s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
        const LilaCapToken *t = &copy.toks[i];
        if (!t->used) continue;
        char p[64], tl[80], tg[144], nt[112];
        sanitize_field(t->principal, p, sizeof(p));
        sanitize_field(t->tool, tl, sizeof(tl));
        sanitize_field(t->target, tg, sizeof(tg));
        sanitize_field(t->note, nt, sizeof(nt));
        fprintf(f, "%s\t%s\t%s\t%s\t%s\t%llu\t%llu\t%d\t%d\t%s\n",
                t->id, p, tl, tg, nt, (unsigned long long)t->issued_ms,
                (unsigned long long)t->expires_ms, t->max_uses, t->uses, t->sig);
    }
    fflush(f);
    int crc = fclose(f);
    if (crc != 0 || rename(tmp, path) != 0) { remove(tmp); return -1; }
    /* Persist the signing key beside the store for reloads (hex). */
    {
        char kpath[600];
        if (snprintf(kpath, sizeof(kpath), "%.540s.key", path) < (int)sizeof(kpath)) {
            char hx[LILA_TOKEN_SECRET_CAP];
            bytes_to_hex(s->secret, 32, hx);
            FILE *kf = fopen(kpath, "wb");
            if (kf) { fputs(hx, kf); fclose(kf); }
        }
    }
    return 0;
}

int lila_tokens_load(LilaTokenStore *s, const char *path) {
    if (!s || !path || !path[0]) return -1;
    s->rejected_on_load = 0;
    /* Load the signing key if present; keep an existing secret otherwise. */
    {
        char kpath[600];
        if (snprintf(kpath, sizeof(kpath), "%.540s.key", path) < (int)sizeof(kpath)) {
            FILE *kf = fopen(kpath, "rb");
            if (kf) {
                char hx[128] = {0};
                size_t n = fread(hx, 1, sizeof(hx) - 1, kf);
                fclose(kf);
                hx[n] = '\0';
                while (n > 0 && (hx[n - 1] == '\n' || hx[n - 1] == '\r')) hx[--n] = '\0';
                (void)lila_tokens_set_secret_hex(s, hx);
            }
        }
    }
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[1024];
    uint32_t max_seq = s->seq;
    int loaded = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t ll = strlen(line);
        while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
        if (ll == 0) continue;
        char *cols[10];
        int nc = 0;
        char *p = line;
        while (nc < 10) {
            cols[nc++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (nc < 10) { s->rejected_on_load++; continue; }
        LilaCapToken t;
        memset(&t, 0, sizeof(t));
        int ok = 0;
        tsafe(t.id, sizeof(t.id), cols[0]);
        tsafe(t.principal, sizeof(t.principal), cols[1]);
        tsafe(t.tool, sizeof(t.tool), cols[2]);
        tsafe(t.target, sizeof(t.target), cols[3]);
        tsafe(t.note, sizeof(t.note), cols[4]);
        t.issued_ms = (uint64_t)strtoull(cols[5], NULL, 10);
        t.expires_ms = (uint64_t)strtoull(cols[6], NULL, 10);
        t.max_uses = atoi(cols[7]);
        t.uses = atoi(cols[8]);
        tsafe(t.sig, sizeof(t.sig), cols[9]);
        if (!t.id[0] || !t.principal[0] || !t.tool[0] || !t.sig[0]) ok = -1;
        if (ok == 0 && !lila_tokens_verify_token(s, &t)) ok = -1;
        if (ok != 0) { s->rejected_on_load++; continue; }
        int slot = -1;
        for (int i = 0; i < LILA_TOKEN_MAX; ++i) {
            if (!s->toks[i].used) { slot = i; break; }
        }
        if (slot < 0) { s->rejected_on_load++; continue; }
        t.used = 1;
        s->toks[slot] = t;
        loaded++;
        if (strncmp(t.id, "tok_", 4) == 0) {
            unsigned num = (unsigned)strtoul(t.id + 4, NULL, 16);
            if (num > max_seq) max_seq = num;
        }
    }
    fclose(f);
    if (max_seq > s->seq) s->seq = max_seq;
    return loaded > 0 || s->rejected_on_load == 0 ? 0 : -2;
}

int lila_tokens_json(const LilaTokenStore *s, uint64_t now_ms, char *out, size_t cap) {
    if (!s || !out || cap < 64) return -1;
    int active = lila_tokens_count_active(s, now_ms);
    size_t o = (size_t)snprintf(out, cap, "{\"count\":%d,\"signed\":true,\"rejected_on_load\":%d,\"tokens\":[",
                                active, s->rejected_on_load);
    int first = 1;
    for (int i = 0; i < LILA_TOKEN_MAX && o + 320 < cap; ++i) {
        const LilaCapToken *t = &s->toks[i];
        if (!t->used || token_expired(t, now_ms) || (t->max_uses > 0 && t->uses >= t->max_uses)) continue;
        int left = t->max_uses > 0 ? (t->max_uses - t->uses) : -1;
        unsigned long long rem_ms = t->expires_ms ? (t->expires_ms > now_ms ? (unsigned long long)(t->expires_ms - now_ms) : 0) : 0;
        o += (size_t)snprintf(out + o, cap - o,
            "%s{\"id\":\"%s\",\"principal\":\"%s\",\"tool\":\"%s\",\"target\":\"%s\",\"note\":\"%s\","
            "\"expires_in_ms\":%llu,\"uses_left\":%d,\"uses\":%d,\"sig_ok\":%s}",
            first ? "" : ",", t->id, t->principal, t->tool, t->target, t->note,
            rem_ms, left, t->uses, lila_tokens_verify_token(s, t) ? "true" : "false");
        first = 0;
    }
    o += (size_t)snprintf(out + o, cap - o, "]}");
    return (int)o;
}
