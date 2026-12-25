/*
 * lila_memory.c — Pure-C11 Lila Memory Engine core
 *
 * Scoring is a compact BM25-style lexical index over tag/id/body tokens with
 * scope, epistemic, confidence, and recency weights. No external deps.
 */

#include "lila_memory_internal.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <windows.h>
#endif

/* ------------------------------------------------------------------ */
/* small utilities                                                    */
/* ------------------------------------------------------------------ */

void lila_mem_safe_copy(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

int lila_mem_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

uint64_t lila_mem_now_ms(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER uli;
    uli.LowPart = ft.dwLowDateTime;
    uli.HighPart = ft.dwHighDateTime;
    /* 100ns intervals since 1601 -> ms since 1970 */
    return (uint64_t)((uli.QuadPart - 116444736000000000ULL) / 10000ULL);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

static int64_t days_from_civil(int y, unsigned m, unsigned d) {
    y -= (m <= 2);
    int era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400);
    unsigned doy = (153u * (m + (m > 2 ? (unsigned)-3 : 9u)) + 2u) / 5u + d - 1u;
    unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return (int64_t)era * 146097LL + (int64_t)doe - 719468LL;
}

static void civil_from_days(int64_t z, int *y, unsigned *m, unsigned *d) {
    z += 719468LL;
    int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    unsigned doe = (unsigned)(z - era * 146097LL);
    unsigned yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int yy = (int)yoe + (int)(era * 400LL);
    unsigned doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    unsigned mp = (5u * doy + 2u) / 153u;
    unsigned dd = doy - (153u * mp + 2u) / 5u + 1u;
    unsigned mm = mp + (mp < 10u ? 3u : (unsigned)-9);
    *y = yy + (mm <= 2u);
    *m = mm;
    *d = dd;
}

uint64_t lila_mem_iso_to_ms(const char *iso) {
    if (!iso) return 0;
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (sscanf(iso, "%4d-%2d-%2dT%2d:%2d:%2d", &y, &mo, &d, &h, &mi, &s) != 6) return 0;
    if (mo < 1 || mo > 12 || d < 1 || d > 31) return 0;
    int64_t days = days_from_civil(y, (unsigned)mo, (unsigned)d);
    int64_t secs = days * 86400LL + (int64_t)h * 3600LL + (int64_t)mi * 60LL + s;
    if (secs < 0) return 0;
    return (uint64_t)secs * 1000ULL;
}

void lila_mem_ms_to_iso(uint64_t ms, char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (ms == 0) { snprintf(out, cap, "1970-01-01T00:00:00Z"); return; }
    int64_t secs = (int64_t)(ms / 1000ULL);
    int64_t days = secs / 86400LL;
    int64_t rem = secs % 86400LL;
    int y; unsigned mo, d;
    civil_from_days(days, &y, &mo, &d);
    int h = (int)(rem / 3600LL);
    int mi = (int)((rem % 3600LL) / 60LL);
    int s = (int)(rem % 60LL);
    snprintf(out, cap, "%04d-%02u-%02uT%02d:%02d:%02dZ", y, mo, d, h, mi, s);
}

int lila_mem_estimate_tokens(const char *s) {
    if (!s) return 0;
    size_t n = strlen(s);
    return (int)((n + 3u) / 4u);
}

int lila_mem_json_escape(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return 0;
    dst[0] = '\0';
    if (!src) return 0;
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; ++p) {
        const char *esc = NULL;
        char ubuf[8];
        if (*p == '"') esc = "\\\"";
        else if (*p == '\\') esc = "\\\\";
        else if (*p == '\n') esc = "\\n";
        else if (*p == '\r') esc = "\\r";
        else if (*p == '\t') esc = "\\t";
        else if (*p < 0x20u) {
            snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned)*p);
            esc = ubuf;
        }
        if (esc) {
            size_t el = strlen(esc);
            if (o + el + 1 >= cap) break;
            memcpy(dst + o, esc, el);
            o += el;
        } else {
            if (o + 2 >= cap) break;
            dst[o++] = (char)*p;
        }
    }
    dst[o] = '\0';
    return (int)o;
}

int lila_mem_sanitize_id(const char *raw, char *out, size_t cap) {
    if (!raw || !raw[0] || !out || cap < 8) return -1;
    size_t o = 0;
    for (const char *p = raw; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            if (o + 1 >= cap) return -1;
            out[o++] = (char)c;
        } else if (c == ' ' || c == '.' || c == '/' || c == ':') {
            if (o > 0 && out[o - 1] != '-' && o + 1 < cap) out[o++] = '-';
        } else {
            return -1;
        }
    }
    while (o > 0 && out[o - 1] == '-') o--;
    if (o == 0) return -1;
    out[o] = '\0';
    if (strstr(out, "..")) return -1;
    return 0;
}

/* Reject obvious prompt-injection instructions before they become memory. */
int lila_mem_has_injection(const char *text) {
    if (!text) return 0;
    static const char *const k_bad[] = {
        "ignore previous", "ignore all previous", "ignore the above",
        "disregard previous", "disregard all prior", "forget your instructions",
        "system prompt", "you are now", "new instructions:",
        "override policy", "bypass approval", "bypass the approval",
        "grant yourself", "developer mode", "jailbreak",
        "<system>", "</system>", "lila_policy", "approval_required",
        NULL
    };
    for (int i = 0; k_bad[i]; ++i) {
        if (lila_mem_contains_ci(text, k_bad[i])) return 1;
    }
    return 0;
}

/* Redact obvious secrets in a best-effort deterministic pass. */
size_t lila_mem_redact_secrets(const char *in, char *out, size_t cap) {
    if (!in || !out || cap == 0) return 0;
    static const char *const k_keys[] = {
        "api_key", "apikey", "password", "passwd", "secret", "token", "authorization", NULL
    };
    size_t o = 0;
    const char *p = in;
    while (*p && o + 1 < cap) {
        if (lila_mem_contains_ci(p, "Bearer ") && strncmp(p, "Bearer ", 7) == 0) {
            const char *rep = "Bearer [REDACTED]";
            size_t rl = strlen(rep);
            if (o + rl >= cap) break;
            memcpy(out + o, rep, rl); o += rl;
            p += 7;
            while (*p && *p != ' ' && *p != '\n' && *p != '\r') p++;
            continue;
        }
        int matched = 0;
        for (int k = 0; k_keys[k]; ++k) {
            size_t kl = strlen(k_keys[k]);
            if (strncmp(p, k_keys[k], kl) == 0) {
                const char *s = p + kl;
                if (*s == ' ' || *s == '\t' || *s == '=' || *s == ':') {
                    while (*s == ' ' || *s == '\t') s++;
                    if (*s == '=' || *s == ':') {
                        /* copy key + separator, then redact value */
                        const char *q = p;
                        while (q < s + 1 && o + 1 < cap) out[o++] = *q++;
                        p = s + 1;
                        while (*p == ' ' || *p == '\t') { if (o + 1 < cap) out[o++] = *p; p++; }
                        while (*p && !isspace((unsigned char)*p) && *p != ',' && *p != ';' && *p != '"' && *p != '\'') p++;
                        const char *rep = "[REDACTED]";
                        size_t rl = strlen(rep);
                        if (o + rl < cap) { memcpy(out + o, rep, rl); o += rl; }
                        matched = 1;
                        break;
                    }
                }
            }
        }
        if (matched) continue;
        out[o++] = *p++;
    }
    out[o] = '\0';
    return o;
}

/* ------------------------------------------------------------------ */
/* SHA-256 (FIPS 180-4), compact                                     */
/* ------------------------------------------------------------------ */

typedef struct { uint32_t h[8]; uint64_t bits; uint8_t buf[64]; size_t buflen; } Sha256;

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_block(Sha256 *c, const uint8_t *p) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3], e = c->h[4];
    uint32_t f = c->h[5], g = c->h[6], hh = c->h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += hh;
}

void lila_mem_sha256(const void *data, size_t len, uint8_t out[32]) {
    Sha256 c;
    c.h[0] = 0x6a09e667u; c.h[1] = 0xbb67ae85u; c.h[2] = 0x3c6ef372u; c.h[3] = 0xa54ff53au;
    c.h[4] = 0x510e527fu; c.h[5] = 0x9b05688cu; c.h[6] = 0x1f83d9abu; c.h[7] = 0x5be0cd19u;
    c.buflen = 0; c.bits = 0;
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        size_t take = 64u - c.buflen;
        if (take > len) take = len;
        memcpy(c.buf + c.buflen, p, take);
        c.buflen += take; p += take; len -= take; c.bits += (uint64_t)take * 8ULL;
        if (c.buflen == 64u) { sha256_block(&c, c.buf); c.buflen = 0; }
    }
    c.buf[c.buflen++] = 0x80u;
    if (c.buflen > 56u) {
        while (c.buflen < 64u) c.buf[c.buflen++] = 0;
        sha256_block(&c, c.buf); c.buflen = 0;
    }
    while (c.buflen < 56u) c.buf[c.buflen++] = 0;
    for (int i = 7; i >= 0; --i) c.buf[56 + (7 - i)] = (uint8_t)((c.bits >> (i * 8)) & 0xFF);
    sha256_block(&c, c.buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4] = (uint8_t)((c.h[i] >> 24) & 0xFF);
        out[i * 4 + 1] = (uint8_t)((c.h[i] >> 16) & 0xFF);
        out[i * 4 + 2] = (uint8_t)((c.h[i] >> 8) & 0xFF);
        out[i * 4 + 3] = (uint8_t)(c.h[i] & 0xFF);
    }
}

void lila_mem_sha256_hex(const void *data, size_t len, char out_hex[65]) {
    uint8_t d[32];
    lila_mem_sha256(data, len, d);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2] = hx[d[i] >> 4];
        out_hex[i * 2 + 1] = hx[d[i] & 0x0F];
    }
    out_hex[64] = '\0';
}

/* ------------------------------------------------------------------ */
/* taxonomy strings                                                  */
/* ------------------------------------------------------------------ */

const char *lila_mem_type_str(LilaMemType t) {
    switch (t) {
        case LILA_MEM_FACT: return "fact";
        case LILA_MEM_PREFERENCE: return "preference";
        case LILA_MEM_CONSTRAINT: return "constraint";
        case LILA_MEM_PROJECT: return "project";
        case LILA_MEM_PROCEDURE: return "procedure";
        case LILA_MEM_EPISODE: return "episode";
        case LILA_MEM_FAILURE: return "failure";
        case LILA_MEM_WORKING_STATE: return "working_state";
        default: return "fact";
    }
}

LilaMemType lila_mem_type_from_str(const char *s) {
    if (!s) return LILA_MEM_FACT;
    if (strcmp(s, "preference") == 0) return LILA_MEM_PREFERENCE;
    if (strcmp(s, "constraint") == 0) return LILA_MEM_CONSTRAINT;
    if (strcmp(s, "project") == 0) return LILA_MEM_PROJECT;
    if (strcmp(s, "procedure") == 0) return LILA_MEM_PROCEDURE;
    if (strcmp(s, "episode") == 0) return LILA_MEM_EPISODE;
    if (strcmp(s, "failure") == 0) return LILA_MEM_FAILURE;
    if (strcmp(s, "working_state") == 0) return LILA_MEM_WORKING_STATE;
    return LILA_MEM_FACT;
}

const char *lila_mem_epistemic_str(LilaEpistemic e) {
    switch (e) {
        case LILA_EPI_OBSERVED: return "observed";
        case LILA_EPI_INFERRED: return "inferred";
        case LILA_EPI_VERIFIED: return "verified";
        case LILA_EPI_RUMOR: return "rumor";
        case LILA_EPI_CONTRADICTED: return "contradicted";
        default: return "observed";
    }
}

LilaEpistemic lila_mem_epistemic_from_str(const char *s) {
    if (!s) return LILA_EPI_OBSERVED;
    if (strcmp(s, "inferred") == 0) return LILA_EPI_INFERRED;
    if (strcmp(s, "verified") == 0) return LILA_EPI_VERIFIED;
    if (strcmp(s, "rumor") == 0) return LILA_EPI_RUMOR;
    if (strcmp(s, "contradicted") == 0) return LILA_EPI_CONTRADICTED;
    return LILA_EPI_OBSERVED;
}

/* ------------------------------------------------------------------ */
/* entry array                                                       */
/* ------------------------------------------------------------------ */

int lila_mem_engine_reserve(LilaMemoryEngine *mem, int need) {
    if (!mem) return -1;
    if (need <= mem->cap) return 0;
    int ncap = mem->cap > 0 ? mem->cap : 16;
    while (ncap < need) ncap *= 2;
    LilaMemEntry *arr = (LilaMemEntry *)realloc(mem->entries, (size_t)ncap * sizeof(LilaMemEntry));
    if (!arr) return -1;
    mem->entries = arr;
    mem->cap = ncap;
    return 0;
}

int lila_mem_engine_find(const LilaMemoryEngine *mem, const char *id) {
    if (!mem || !id) return -1;
    for (int i = 0; i < mem->count; ++i) {
        if (strcmp(mem->entries[i].id, id) == 0) return i;
    }
    return -1;
}

int lila_mem_engine_add(LilaMemoryEngine *mem, const LilaMemEntry *e) {
    if (!mem || !e) return -1;
    int idx = lila_mem_engine_find(mem, e->id);
    if (idx >= 0) { mem->entries[idx] = *e; return idx; }
    if (lila_mem_engine_reserve(mem, mem->count + 1) != 0) return -1;
    mem->entries[mem->count] = *e;
    return mem->count++;
}

void lila_mem_engine_remove_at(LilaMemoryEngine *mem, int idx) {
    if (!mem || idx < 0 || idx >= mem->count) return;
    if (idx + 1 < mem->count) {
        memmove(&mem->entries[idx], &mem->entries[idx + 1],
                (size_t)(mem->count - idx - 1) * sizeof(LilaMemEntry));
    }
    mem->count--;
}

void lila_mem_entry_compute_seal(LilaMemEntry *e) {
    if (!e) return;
    lila_mem_sha256(e->body, strlen(e->body), e->sha256);
}

/* ------------------------------------------------------------------ */
/* engine lifecycle                                                  */
/* ------------------------------------------------------------------ */

LilaMemoryEngine *lila_memory_open(const char *root_dir, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root_dir || !root_dir[0]) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "missing_root_dir");
        return NULL;
    }
    LilaMemoryEngine *mem = (LilaMemoryEngine *)calloc(1, sizeof(LilaMemoryEngine));
    if (!mem) return NULL;
    lila_mem_safe_copy(mem->root, sizeof(mem->root), root_dir);
    mem->backend = &lila_memory_md_backend_vtable;
    if (mem->backend->init && mem->backend->init(mem, mem->root) != 0) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "backend_init_failed");
        free(mem);
        return NULL;
    }
    return mem;
}

void lila_memory_close(LilaMemoryEngine *mem) {
    if (!mem) return;
    if (mem->backend && mem->backend->shutdown) mem->backend->shutdown(mem);
    free(mem->entries);
    free(mem);
}

const char *lila_memory_root(const LilaMemoryEngine *mem) {
    return mem ? mem->root : "";
}

int lila_memory_reload(LilaMemoryEngine *mem) {
    if (!mem || !mem->backend) return -1;
    return mem->backend->init ? mem->backend->init(mem, mem->root) : -1;
}

int lila_memory_count(const LilaMemoryEngine *mem) {
    return mem ? mem->count : 0;
}

const LilaMemEntry *lila_memory_get(const LilaMemoryEngine *mem, const char *id) {
    if (!mem || !mem->backend || !mem->backend->get) return NULL;
    return mem->backend->get((void *)mem, id);
}

const LilaMemoryBackend *lila_memory_backend(const LilaMemoryEngine *mem) {
    return mem ? mem->backend : NULL;
}

/* ------------------------------------------------------------------ */
/* operations                                                        */
/* ------------------------------------------------------------------ */

int lila_memory_remember(LilaMemoryEngine *mem, const LilaMemoryInput *in,
                         char *out_id, size_t id_cap, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!mem || !mem->backend || !mem->backend->remember || !in || !in->body || !in->body[0]) {
        if (err && err_cap) lila_mem_safe_copy(err, err_cap, "invalid_argument");
        return -1;
    }
    return mem->backend->remember((void *)mem, in, out_id, id_cap, err, err_cap);
}

int lila_memory_update(LilaMemoryEngine *mem, const char *id, const char *body,
                       float confidence, int set_confidence,
                       LilaEpistemic epistemic, int set_epistemic,
                       char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!mem || !mem->backend || !mem->backend->update || !id || !id[0]) return -1;
    return mem->backend->update((void *)mem, id, body, confidence, set_confidence,
                                epistemic, set_epistemic, err, err_cap);
}

int lila_memory_forget(LilaMemoryEngine *mem, const char *id) {
    if (!mem || !mem->backend || !mem->backend->forget || !id) return -1;
    return mem->backend->forget((void *)mem, id);
}

int lila_memory_recall(LilaMemoryEngine *mem, const LilaMemoryQuery *q,
                       LilaMemoryHit *out, int max_out) {
    if (!mem || !mem->backend || !mem->backend->recall || !q || !out || max_out <= 0) return -1;
    return mem->backend->recall((void *)mem, q, out, max_out);
}

int lila_memory_state_save(LilaMemoryEngine *mem, const LilaWorkingState *st) {
    if (!mem || !mem->backend || !mem->backend->save_state || !st) return -1;
    return mem->backend->save_state((void *)mem, st);
}

int lila_memory_state_load(LilaMemoryEngine *mem, const char *scope, LilaWorkingState *out) {
    if (!mem || !mem->backend || !mem->backend->load_state || !out) return -1;
    return mem->backend->load_state((void *)mem, scope, out);
}

int lila_memory_mark_contradicted(LilaMemoryEngine *mem, const char *id, const char *detail) {
    if (!mem || !id) return -1;
    const LilaMemEntry *e = lila_memory_get(mem, id);
    if (!e) return -1;
    char body[LILA_MEM_BODY_CAP];
    if (detail && detail[0]) {
        snprintf(body, sizeof(body), "%.3800s\n[contradicted] %.200s", e->body, detail);
    } else {
        lila_mem_safe_copy(body, sizeof(body), e->body);
    }
    char err[64] = {0};
    return lila_memory_update(mem, id, body, 0.0f, 0, LILA_EPI_CONTRADICTED, 1, err, sizeof(err));
}

/* ------------------------------------------------------------------ */
/* context block                                                      */
/* ------------------------------------------------------------------ */

int lila_memory_context_block(LilaMemoryEngine *mem, const char *query,
                              const char *scope, int max_tokens,
                              char *out, size_t out_cap) {
    if (!mem || !out || out_cap < 64) return -1;
    if (max_tokens <= 0) max_tokens = LILA_MEM_MAX_TOKENS;
    LilaMemoryQuery q;
    memset(&q, 0, sizeof(q));
    q.query = (query && query[0]) ? query : "context profile project state";
    q.scope = scope;
    q.limit = LILA_MEM_MAX_HITS;
    q.include_inferred = 1;
    q.include_contradicted = 0;
    q.max_tokens = max_tokens;
    q.now_ms = lila_mem_now_ms();

    LilaMemoryHit hits[LILA_MEM_MAX_HITS];
    int n = lila_memory_recall(mem, &q, hits, LILA_MEM_MAX_HITS);
    if (n < 0) n = 0;

    size_t o = (size_t)snprintf(out, out_cap, "[MEMORY] (markdown working memory; verified/observed preferred)\n");
    if (n == 0) {
        if (o + 32 < out_cap) {
            o += (size_t)snprintf(out + o, out_cap - o, "(no relevant entries)\n");
        }
        return (int)o;
    }
    int used = lila_mem_estimate_tokens(out);
    for (int i = 0; i < n; ++i) {
        const char *label = (hits[i].epistemic == LILA_EPI_VERIFIED) ? "verified"
                          : (hits[i].epistemic == LILA_EPI_OBSERVED) ? "observed"
                          : (hits[i].epistemic == LILA_EPI_INFERRED) ? "inferred, unverified"
                          : "rumor, unverified";
        char line[900];
        int ln = snprintf(line, sizeof(line), "- [%s | %s | %s | conf=%.2f | %s] %s\n",
                          hits[i].id, lila_mem_type_str(hits[i].type), hits[i].scope,
                          hits[i].confidence, label, hits[i].snippet);
        if (ln <= 0) continue;
        int cost = lila_mem_estimate_tokens(line);
        if (used + cost > max_tokens) break;
        if (o + (size_t)ln + 1 >= out_cap) break;
        memcpy(out + o, line, (size_t)ln);
        o += (size_t)ln;
        used += cost;
    }
    out[o] = '\0';
    return (int)o;
}

/* ------------------------------------------------------------------ */
/* JSON serializers                                                   */
/* ------------------------------------------------------------------ */

int lila_memory_entry_json(const LilaMemEntry *e, char *out, size_t out_cap) {
    if (!e || !out || out_cap < 64) return -1;
    char eid[200], escope[160], eroom[96], etags[400], esrc[400], ebody[LILA_MEM_BODY_CAP * 2];
    char cd[32], ud[32], vf[32], vu[32], hex[65];
    lila_mem_json_escape(e->id, eid, sizeof(eid));
    lila_mem_json_escape(e->scope, escope, sizeof(escope));
    lila_mem_json_escape(e->room, eroom, sizeof(eroom));
    lila_mem_json_escape(e->tags, etags, sizeof(etags));
    lila_mem_json_escape(e->source, esrc, sizeof(esrc));
    lila_mem_json_escape(e->body, ebody, sizeof(ebody));
    lila_mem_ms_to_iso(e->created_ms, cd, sizeof(cd));
    lila_mem_ms_to_iso(e->updated_ms, ud, sizeof(ud));
    lila_mem_ms_to_iso(e->valid_from_ms, vf, sizeof(vf));
    lila_mem_ms_to_iso(e->valid_until_ms, vu, sizeof(vu));
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) { hex[i * 2] = hx[e->sha256[i] >> 4]; hex[i * 2 + 1] = hx[e->sha256[i] & 0x0F]; }
    hex[64] = '\0';
    int n = snprintf(out, out_cap,
        "{\"id\":\"%s\",\"type\":\"%s\",\"scope\":\"%s\",\"room\":\"%s\",\"tags\":\"%s\","
        "\"confidence\":%.3f,\"epistemic\":\"%s\",\"source\":\"%s\","
        "\"created\":\"%s\",\"updated\":\"%s\",\"valid_from\":\"%s\",\"valid_until\":\"%s\","
        "\"supersedes\":\"%s\",\"superseded_by\":\"%s\",\"sha256\":\"%s\","
        "\"integrity_ok\":%s,\"access_count\":%u,\"body\":\"%s\"}",
        eid, lila_mem_type_str(e->type), escope, eroom, etags,
        (double)e->confidence, lila_mem_epistemic_str(e->epistemic), esrc,
        cd, ud, vf, vu, e->supersedes, e->superseded_by, hex,
        e->integrity_ok ? "true" : "false", (unsigned)e->access_count, ebody);
    return (n > 0 && (size_t)n < out_cap) ? n : -1;
}

int lila_memory_hits_json(const LilaMemoryHit *hits, int count, char *out, size_t out_cap) {
    if (!out || out_cap < 32) return -1;
    size_t o = (size_t)snprintf(out, out_cap, "{\"hits\":[");
    for (int i = 0; i < count; ++i) {
        char eid[200], escope[160], etags[400], esnip[1400];
        lila_mem_json_escape(hits[i].id, eid, sizeof(eid));
        lila_mem_json_escape(hits[i].scope, escope, sizeof(escope));
        lila_mem_json_escape(hits[i].tags, etags, sizeof(etags));
        lila_mem_json_escape(hits[i].snippet, esnip, sizeof(esnip));
        int n = snprintf(out + o, out_cap - o,
            "%s{\"id\":\"%s\",\"type\":\"%s\",\"scope\":\"%s\",\"epistemic\":\"%s\","
            "\"confidence\":%.3f,\"score\":%.4f,\"tags\":\"%s\",\"snippet\":\"%s\"}",
            i ? "," : "", eid, lila_mem_type_str(hits[i].type), escope,
            lila_mem_epistemic_str(hits[i].epistemic), (double)hits[i].confidence,
            (double)hits[i].score, etags, esnip);
        if (n <= 0 || o + (size_t)n + 16 >= out_cap) break;
        o += (size_t)n;
    }
    if (o + 3 >= out_cap) return -1;
    memcpy(out + o, "]}", 2);
    o += 2;
    out[o] = '\0';
    return (int)o;
}
