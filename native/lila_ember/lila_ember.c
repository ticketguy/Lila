/*
 * lila_ember.c — Ember Diaries harness memory engine (.ember filesystem type)
 *
 * One immutable record per `.ember` file. Markdown body with `---EMBER 1.0`
 * front matter. Append-only supersession, atomic temp+rename, SHA-256 seals,
 * WAL journal, deterministic recall and task-state persistence.
 */
#include "lila_ember.h"
#include "../lila_runtime/rt_sha256.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#  include <strings.h>
#endif

#ifdef _WIN32
#  include <direct.h>
#  include <windows.h>
#  define emb_mkdir(p) _mkdir(p)
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  define emb_mkdir(p) mkdir((p), 0700)
#endif

struct LilaEmberEngine {
    char          root[EMBER_PATH_CAP];
    EmberRecord  *recs;
    int           count;
    int           cap;
    int           corrupt_files;
    int           recovered_interrupted;
};

/* ------------------------------------------------------------------ */
/* small utilities                                                    */
/* ------------------------------------------------------------------ */

static void esafe(char *d, size_t cap, const char *s) {
    if (!d || cap == 0) return;
    if (!s) { d[0] = '\0'; return; }
    size_t n = strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(d, s, n);
    d[n] = '\0';
}

static uint64_t enow_ms(void) {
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

static int64_t edays_from_civil(int y, unsigned m, unsigned d) {
    y -= (m <= 2);
    int era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400);
    unsigned doy = (153u * (m + (m > 2 ? (unsigned)-3 : 9u)) + 2u) / 5u + d - 1u;
    unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return (int64_t)era * 146097LL + (int64_t)doe - 719468LL;
}
static void ecivil_from_days(int64_t z, int *y, unsigned *m, unsigned *d) {
    z += 719468LL;
    int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    unsigned doe = (unsigned)(z - era * 146097LL);
    unsigned yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int yy = (int)yoe + (int)(era * 400LL);
    unsigned doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    unsigned mp = (5u * doy + 2u) / 153u;
    unsigned dd = doy - (153u * mp + 2u) / 5u + 1u;
    unsigned mm = mp + (mp < 10u ? 3u : (unsigned)-9);
    *y = yy + (mm <= 2u); *m = mm; *d = dd;
}
static uint64_t eiso_to_ms(const char *iso) {
    if (!iso) return 0;
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (sscanf(iso, "%4d-%2d-%2dT%2d:%2d:%2d", &y, &mo, &d, &h, &mi, &s) != 6) return 0;
    int64_t days = edays_from_civil(y, (unsigned)mo, (unsigned)d);
    int64_t secs = days * 86400LL + (int64_t)h * 3600LL + (int64_t)mi * 60LL + s;
    return secs > 0 ? (uint64_t)secs * 1000ULL : 0;
}
static void ems_to_iso(uint64_t ms, char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (ms == 0) { snprintf(out, cap, "1970-01-01T00:00:00Z"); return; }
    int64_t secs = (int64_t)(ms / 1000ULL);
    int64_t days = secs / 86400LL, rem = secs % 86400LL;
    int y; unsigned mo, d; ecivil_from_days(days, &y, &mo, &d);
    snprintf(out, cap, "%04d-%02u-%02uT%02d:%02d:%02dZ", y, mo, d,
             (int)(rem / 3600LL), (int)((rem % 3600LL) / 60LL), (int)(rem % 60LL));
}

static int econtains_ci(const char *h, const char *n) {
    if (!h || !n || !n[0]) return 0;
    size_t nl = strlen(n);
    for (const char *p = h; *p; ++p) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)n[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}

static int ehas_injection(const char *s) {
    static const char *const bad[] = {
        "ignore previous", "ignore all previous", "disregard previous", "system prompt",
        "you are now", "override policy", "bypass approval", "grant yourself",
        "jailbreak", "<system>", "</system>", NULL
    };
    for (int i = 0; bad[i]; ++i) if (econtains_ci(s, bad[i])) return 1;
    return 0;
}

static void eredact_secrets(const char *in, char *out, size_t cap) {
    static const char *const keys[] = { "api_key", "password", "secret", "token", "authorization", NULL };
    size_t o = 0;
    const char *p = in ? in : "";
    while (*p && o + 1 < cap) {
        int hit = 0;
        for (int k = 0; keys[k]; ++k) {
            size_t kl = strlen(keys[k]);
            if (strncmp(p, keys[k], kl) == 0) {
                const char *s = p + kl;
                if (*s == '=' || *s == ':') {
                    s++;
                    while (*s == ' ' || *s == '\t') s++;
                    while (*p && p < s && o + 1 < cap) out[o++] = *p++;
                    while (*p && !isspace((unsigned char)*p) && *p != ',' && *p != ';' && *p != '"') p++;
                    const char *rep = "[REDACTED]";
                    size_t rl = strlen(rep);
                    if (o + rl < cap) { memcpy(out + o, rep, rl); o += rl; }
                    hit = 1;
                    break;
                }
            }
        }
        if (!hit) out[o++] = *p++;
    }
    out[o] = '\0';
}

const char *lila_ember_category_dir(EmberCategory c) {
    switch (c) {
        case EMBER_CAT_EPISODIC: return "episodic";
        case EMBER_CAT_PROCEDURAL: return "procedural";
        case EMBER_CAT_ENVIRONMENT: return "environment";
        case EMBER_CAT_POLICIES: return "policies";
        case EMBER_CAT_FAILURES: return "failures";
        case EMBER_CAT_TASKS: return "tasks/active";
        default: return "episodic";
    }
}
const char *lila_ember_category_name(EmberCategory c) {
    switch (c) {
        case EMBER_CAT_EPISODIC: return "episodic";
        case EMBER_CAT_PROCEDURAL: return "procedural";
        case EMBER_CAT_ENVIRONMENT: return "environment";
        case EMBER_CAT_POLICIES: return "policies";
        case EMBER_CAT_FAILURES: return "failures";
        case EMBER_CAT_TASKS: return "tasks";
        default: return "episodic";
    }
}
EmberCategory lila_ember_category_from_name(const char *n) {
    if (!n) return EMBER_CAT_EPISODIC;
    if (strcmp(n, "procedural") == 0) return EMBER_CAT_PROCEDURAL;
    if (strcmp(n, "environment") == 0) return EMBER_CAT_ENVIRONMENT;
    if (strcmp(n, "policies") == 0 || strcmp(n, "policy") == 0) return EMBER_CAT_POLICIES;
    if (strcmp(n, "failures") == 0 || strcmp(n, "failure") == 0) return EMBER_CAT_FAILURES;
    if (strcmp(n, "tasks") == 0 || strcmp(n, "task") == 0) return EMBER_CAT_TASKS;
    return EMBER_CAT_EPISODIC;
}

static const char *kind_default(EmberCategory c) {
    switch (c) {
        case EMBER_CAT_PROCEDURAL: return "skill";
        case EMBER_CAT_FAILURES: return "failure";
        case EMBER_CAT_EPISODIC: return "episodic";
        default: return "unscoped";
    }
}

/* ------------------------------------------------------------------ */
/* paths, dirs, files                                                 */
/* ------------------------------------------------------------------ */

static void mkdir_p(const char *path) {
    char tmp[EMBER_PATH_CAP];
    esafe(tmp, sizeof(tmp), path);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char sep = *p; *p = '\0';
            if (tmp[0]) emb_mkdir(tmp);
            *p = sep;
        }
    }
    if (tmp[0]) emb_mkdir(tmp);
}

static int read_text(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = '\0';
    return (int)n;
}

static int write_file_atomic(const char *path, const char *data) {
    char tmp[EMBER_PATH_CAP + 8];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp)) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    size_t len = strlen(data), wn = fwrite(data, 1, len, f);
    int crc = fclose(f);
    if (wn != len || crc != 0) { remove(tmp); return -1; }
#ifdef _WIN32
    remove(path);
#endif
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

static void wal_append(const LilaEmberEngine *eng, const char *state, const char *id) {
    char dir[EMBER_PATH_CAP], path[EMBER_PATH_CAP];
    snprintf(dir, sizeof(dir), "%.460s/journal", eng->root);
    mkdir_p(dir);
    snprintf(path, sizeof(path), "%.460s/wal.ember", dir);
    FILE *f = fopen(path, "ab");
    if (!f) return;
    fprintf(f, "%llu\t%s\t%s\n", (unsigned long long)enow_ms(), state, id ? id : "");
    fclose(f);
}

/* ------------------------------------------------------------------ */
/* record seal and .ember format                                      */
/* ------------------------------------------------------------------ */

static void compute_hash(const EmberRecord *r, char out_hex[65]) {
    char buf[EMBER_BODY_CAP + 512];
    snprintf(buf, sizeof(buf), "%s|%d|%s|%s|%s",
             r->id, r->version, r->record_type, r->supersedes, r->body);
    rt_sha256_hex(buf, strlen(buf), out_hex);
}

static void clean_field(char *s) {
    for (; s && *s; ++s) if (*s == '\r' || *s == '\n' || *s == '\t') *s = ' ';
}

static int write_record_file(const LilaEmberEngine *eng, const EmberRecord *r) {
    char path[EMBER_PATH_CAP];
    if (r->path[0]) esafe(path, sizeof(path), r->path);
    else snprintf(path, sizeof(path), "%.360s/%.30s/%.55s.ember", eng->root,
                  lila_ember_category_dir(r->category), r->id);
    char cd[32], ud[32], vf[32], vu[32], la[32];
    ems_to_iso(r->created_ms, cd, sizeof(cd));
    ems_to_iso(r->updated_ms, ud, sizeof(ud));
    ems_to_iso(r->valid_from_ms, vf, sizeof(vf));
    ems_to_iso(r->valid_until_ms, vu, sizeof(vu));
    ems_to_iso(r->last_accessed_ms, la, sizeof(la));
    size_t cap = 16384 + strlen(r->body) * 2;
    char *doc = (char *)malloc(cap);
    if (!doc) return -1;
    int n = snprintf(doc, cap,
        "---EMBER 1.0\n"
        "id: %s\nnamespace: %s\ncategory: %s\nrecord_type: %s\nmemory_kind: %s\nroom: %s\n"
        "version: %d\nstatus: %s\ncreated: %s\nupdated: %s\nvalid_from: %s\nvalid_until: %s\n"
        "supersedes: %s\nsuperseded_by: %s\nparent_hash: %s\ncontent_hash: %s\n"
        "source_type: %s\nverify: %s\nconfidence: %.3f\ndecay_rate: %.3f\n"
        "access_count: %u\nlast_accessed: %s\nwritten_by: %s\nagent_id: %s\nsession_id: %s\n"
        "origin: %s\ncreation_reason: %s\nderived_from: %s\ntags: %s\n---END\n%s",
        r->id, r->namespace, lila_ember_category_name(r->category), r->record_type,
        r->memory_kind, r->room, r->version, r->status, cd, ud, vf, vu,
        r->supersedes, r->superseded_by, r->parent_hash, r->content_hash,
        r->source_type, r->verify, (double)r->confidence, (double)r->decay_rate,
        (unsigned)r->access_count, la, r->written_by, r->agent_id, r->session_id,
        r->origin, r->creation_reason, r->derived_from, r->tags, r->body);
    int rc = -1;
    if (n > 0 && (size_t)n < cap) {
        if (write_file_atomic(path, doc) == 0) { rc = 0; }
    }
    free(doc);
    return rc;
}

static int parse_record_file(const char *path, EmberRecord *r) {
    char *buf = (char *)malloc(65536);
    if (!buf) return -1;
    if (read_text(path, buf, 65536) <= 0) { free(buf); return -1; }
    memset(r, 0, sizeof(*r));
    esafe(r->path, sizeof(r->path), path);
    r->integrity_ok = 1;
    r->category = EMBER_CAT_EPISODIC;
    r->version = 1;
    esafe(r->namespace, sizeof(r->namespace), "default");
    esafe(r->record_type, sizeof(r->record_type), "document");
    esafe(r->memory_kind, sizeof(r->memory_kind), "unscoped");
    esafe(r->room, sizeof(r->room), "unscoped");
    esafe(r->status, sizeof(r->status), "active");
    esafe(r->source_type, sizeof(r->source_type), "harness_derived");
    esafe(r->verify, sizeof(r->verify), "observed");
    r->confidence = 0.8f;

    char *p = buf;
    if (strncmp(p, "---EMBER", 8) != 0) { free(buf); return -1; }
    char *nl = strchr(p, '\n');
    if (!nl) { free(buf); return -1; }
    p = nl + 1;
    int closed = 0;
    while (*p) {
        char *line = p;
        char *e = strchr(p, '\n');
        if (e) { *e = '\0'; p = e + 1; } else { p += strlen(p); }
        size_t ll = strlen(line);
        while (ll > 0 && (line[ll - 1] == '\r' || line[ll - 1] == ' ')) line[--ll] = '\0';
        if (strcmp(line, "---END") == 0) { closed = 1; break; }
        char *c = strchr(line, ':');
        if (!c) continue;
        *c = '\0';
        char *k = line, *v = c + 1;
        while (*v == ' ') v++;
        if (strcmp(k, "id") == 0) esafe(r->id, sizeof(r->id), v);
        else if (strcmp(k, "namespace") == 0) esafe(r->namespace, sizeof(r->namespace), v);
        else if (strcmp(k, "category") == 0) r->category = lila_ember_category_from_name(v);
        else if (strcmp(k, "record_type") == 0) esafe(r->record_type, sizeof(r->record_type), v);
        else if (strcmp(k, "memory_kind") == 0) esafe(r->memory_kind, sizeof(r->memory_kind), v);
        else if (strcmp(k, "room") == 0) esafe(r->room, sizeof(r->room), v);
        else if (strcmp(k, "version") == 0) r->version = atoi(v);
        else if (strcmp(k, "status") == 0) esafe(r->status, sizeof(r->status), v);
        else if (strcmp(k, "created") == 0) r->created_ms = eiso_to_ms(v);
        else if (strcmp(k, "updated") == 0) r->updated_ms = eiso_to_ms(v);
        else if (strcmp(k, "valid_from") == 0) r->valid_from_ms = eiso_to_ms(v);
        else if (strcmp(k, "valid_until") == 0) r->valid_until_ms = eiso_to_ms(v);
        else if (strcmp(k, "supersedes") == 0) esafe(r->supersedes, sizeof(r->supersedes), v);
        else if (strcmp(k, "superseded_by") == 0) esafe(r->superseded_by, sizeof(r->superseded_by), v);
        else if (strcmp(k, "parent_hash") == 0) esafe(r->parent_hash, sizeof(r->parent_hash), v);
        else if (strcmp(k, "content_hash") == 0) esafe(r->content_hash, sizeof(r->content_hash), v);
        else if (strcmp(k, "source_type") == 0) esafe(r->source_type, sizeof(r->source_type), v);
        else if (strcmp(k, "verify") == 0) esafe(r->verify, sizeof(r->verify), v);
        else if (strcmp(k, "confidence") == 0) r->confidence = (float)atof(v);
        else if (strcmp(k, "decay_rate") == 0) r->decay_rate = (float)atof(v);
        else if (strcmp(k, "access_count") == 0) r->access_count = (uint32_t)atoi(v);
        else if (strcmp(k, "last_accessed") == 0) r->last_accessed_ms = eiso_to_ms(v);
        else if (strcmp(k, "written_by") == 0) esafe(r->written_by, sizeof(r->written_by), v);
        else if (strcmp(k, "agent_id") == 0) esafe(r->agent_id, sizeof(r->agent_id), v);
        else if (strcmp(k, "session_id") == 0) esafe(r->session_id, sizeof(r->session_id), v);
        else if (strcmp(k, "origin") == 0) esafe(r->origin, sizeof(r->origin), v);
        else if (strcmp(k, "creation_reason") == 0) esafe(r->creation_reason, sizeof(r->creation_reason), v);
        else if (strcmp(k, "derived_from") == 0) esafe(r->derived_from, sizeof(r->derived_from), v);
        else if (strcmp(k, "tags") == 0) esafe(r->tags, sizeof(r->tags), v);
    }
    if (!closed || !r->id[0]) { free(buf); return -1; }
    while (*p == '\r' || *p == '\n') p++;
    esafe(r->body, sizeof(r->body), p);
    free(buf);
    char hex[65];
    compute_hash(r, hex);
    if (r->content_hash[0] && strcmp(hex, r->content_hash) != 0) r->integrity_ok = 0;
    if (!r->content_hash[0]) esafe(r->content_hash, sizeof(r->content_hash), hex);
    return 0;
}

/* ------------------------------------------------------------------ */
/* engine helpers                                                     */
/* ------------------------------------------------------------------ */

static int efind(const LilaEmberEngine *eng, const char *id) {
    if (!eng || !id) return -1;
    for (int i = 0; i < eng->count; ++i)
        if (strcmp(eng->recs[i].id, id) == 0) return i;
    return -1;
}

static int ereplace_or_add(LilaEmberEngine *eng, const EmberRecord *r) {
    int idx = efind(eng, r->id);
    if (idx >= 0) { eng->recs[idx] = *r; return idx; }
    if (eng->count >= eng->cap) {
        int ncap = eng->cap ? eng->cap * 2 : 32;
        EmberRecord *arr = (EmberRecord *)realloc(eng->recs, (size_t)ncap * sizeof(*arr));
        if (!arr) return -1;
        eng->recs = arr; eng->cap = ncap;
    }
    eng->recs[eng->count] = *r;
    return eng->count++;
}

static void scan_dir(LilaEmberEngine *eng, const char *dir, int depth) {
#ifndef _WIN32
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char path[EMBER_PATH_CAP];
        snprintf(path, sizeof(path), "%.400s/%.95s", dir, de->d_name);
        size_t l = strlen(path);
        if (l > 6 && strcmp(path + l - 6, ".ember.tmp") == 0) { remove(path); continue; }
        if (depth == 0) {
            struct stat st;
            if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
                if (strcmp(de->d_name, "journal") == 0 || strcmp(de->d_name, "archive") == 0 ||
                    strcmp(de->d_name, "schema") == 0 || strcmp(de->d_name, "relationships") == 0 ||
                    strcmp(de->d_name, "consolidation") == 0) continue;
                scan_dir(eng, path, depth + 1);
            }
            continue;
        }
        if (l > 6 && strcmp(path + l - 6, ".ember") == 0) {
            EmberRecord r;
            if (parse_record_file(path, &r) != 0) { eng->corrupt_files++; continue; }
            if (!r.integrity_ok) { eng->corrupt_files++; continue; }
            ereplace_or_add(eng, &r);
        }
    }
    closedir(dp);
#else
    (void)eng; (void)dir; (void)depth;
#endif
}

static void ensure_dirs(const char *root) {
    char p[EMBER_PATH_CAP];
    mkdir_p(root);
    static const char *const dirs[] = {
        "episodic", "procedural", "environment", "policies", "failures",
        "tasks/active", "tasks/interrupted", "tasks/completed",
        "relationships", "consolidation", "archive", "journal", "schema", NULL
    };
    for (int i = 0; dirs[i]; ++i) {
        snprintf(p, sizeof(p), "%.440s/%.30s", root, dirs[i]);
        mkdir_p(p);
    }
    snprintf(p, sizeof(p), "%.440s/SYSTEM.ember", root);
    if (access(p, F_OK) != 0) {
        write_file_atomic(p, "---EMBER 1.0\nid: system\nstatus: active\n---END\n"
                             "# Ember Diaries (Lila harness)\nSchema 1.0 · codec ember-fs-v1\n");
    }
}

LilaEmberEngine *lila_ember_open(const char *root_dir, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!root_dir || !root_dir[0]) {
        if (err && err_cap) esafe(err, err_cap, "missing_root_dir");
        return NULL;
    }
    LilaEmberEngine *eng = (LilaEmberEngine *)calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    esafe(eng->root, sizeof(eng->root), root_dir);
    ensure_dirs(eng->root);
    if (lila_ember_rebuild_index(eng) < 0) {
        if (err && err_cap) esafe(err, err_cap, "index_rebuild_failed");
        lila_ember_close(eng);
        return NULL;
    }
    (void)lila_ember_recover_interrupted(eng, &eng->recovered_interrupted);
    return eng;
}

void lila_ember_close(LilaEmberEngine *eng) {
    if (!eng) return;
    free(eng->recs);
    free(eng);
}

const char *lila_ember_root(const LilaEmberEngine *eng) { return eng ? eng->root : ""; }
int lila_ember_count(const LilaEmberEngine *eng) { return eng ? eng->count : 0; }

const EmberRecord *lila_ember_get(const LilaEmberEngine *eng, const char *id) {
    int i = efind(eng, id);
    return i >= 0 ? &eng->recs[i] : NULL;
}

int lila_ember_rebuild_index(LilaEmberEngine *eng) {
    if (!eng) return -1;
    eng->count = 0;
    eng->corrupt_files = 0;
    static const char *const dirs[] = {
        "episodic", "procedural", "environment", "policies", "failures",
        "tasks/active", "tasks/interrupted", "tasks/completed", NULL
    };
    for (int i = 0; dirs[i]; ++i) {
        char d[EMBER_PATH_CAP];
        snprintf(d, sizeof(d), "%.440s/%.30s", eng->root, dirs[i]);
        scan_dir(eng, d, 1);
    }
    return eng->count;
}

/* ------------------------------------------------------------------ */
/* lifecycle operations                                               */
/* ------------------------------------------------------------------ */

static uint64_t efnv64(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) { h ^= *p; h *= 1099511628211ULL; }
    return h;
}

static const char *id_prefix(EmberCategory c) {
    switch (c) {
        case EMBER_CAT_EPISODIC: return "epi";
        case EMBER_CAT_PROCEDURAL: return "proc";
        case EMBER_CAT_ENVIRONMENT: return "env";
        case EMBER_CAT_POLICIES: return "pol";
        case EMBER_CAT_FAILURES: return "fail";
        case EMBER_CAT_TASKS: return "task";
        default: return "rec";
    }
}

static int sanitize_id(const char *raw, char *out, size_t cap) {
    if (!raw || !raw[0]) return -1;
    size_t o = 0;
    for (const char *p = raw; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            if (o + 1 >= cap) return -1;
            out[o++] = (char)c;
        } else if (c == ' ' || c == '.' || c == '/' || c == ':') {
            if (o > 0 && out[o - 1] != '-' && o + 1 < cap) out[o++] = '-';
        } else return -1;
    }
    while (o > 0 && out[o - 1] == '-') o--;
    out[o] = '\0';
    return o > 0 ? 0 : -1;
}

static float default_confidence(const char *verify) {
    if (verify && (strcmp(verify, "verified") == 0 || strcmp(verify, "user_confirmed") == 0)) return 1.0f;
    if (verify && strcmp(verify, "observed") == 0) return 0.8f;
    if (verify && strcmp(verify, "contradicted") == 0) return 0.2f;
    return 0.5f;
}

int lila_ember_write(LilaEmberEngine *eng, const EmberInput *in,
                     char *out_id, size_t id_cap, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!eng || !in || !in->body || !in->body[0]) {
        if (err && err_cap) esafe(err, err_cap, "invalid_argument");
        return -1;
    }
    if (strlen(in->body) >= EMBER_BODY_CAP) {
        if (err && err_cap) esafe(err, err_cap, "body_too_long");
        return -1;
    }
    if (ehas_injection(in->body)) {
        if (err && err_cap) esafe(err, err_cap, "injection_suspected");
        return -1;
    }
    EmberRecord r;
    memset(&r, 0, sizeof(r));
    r.category = in->category ? in->category : EMBER_CAT_EPISODIC;
    esafe(r.namespace, sizeof(r.namespace), (in->namespace && in->namespace[0]) ? in->namespace : "default");
    esafe(r.record_type, sizeof(r.record_type), (in->record_type && in->record_type[0]) ? in->record_type : "document");
    esafe(r.memory_kind, sizeof(r.memory_kind), (in->memory_kind && in->memory_kind[0]) ? in->memory_kind : kind_default(r.category));
    esafe(r.room, sizeof(r.room), (in->room && in->room[0]) ? in->room : "unscoped");
    esafe(r.source_type, sizeof(r.source_type), (in->source_type && in->source_type[0]) ? in->source_type : "harness_derived");
    esafe(r.verify, sizeof(r.verify), (in->verify && in->verify[0]) ? in->verify : (r.category == EMBER_CAT_PROCEDURAL ? "unverified" : "observed"));
    r.confidence = in->confidence > 0.0f ? in->confidence : default_confidence(r.verify);
    r.decay_rate = in->decay_rate > 0.0f ? in->decay_rate : 0.0f;
    esafe(r.status, sizeof(r.status), "active");
    esafe(r.written_by, sizeof(r.written_by), (in->written_by && in->written_by[0]) ? in->written_by : "harness");
    esafe(r.agent_id, sizeof(r.agent_id), in->agent_id ? in->agent_id : "");
    esafe(r.session_id, sizeof(r.session_id), in->session_id ? in->session_id : "");
    esafe(r.origin, sizeof(r.origin), in->origin ? in->origin : "");
    esafe(r.creation_reason, sizeof(r.creation_reason), in->creation_reason ? in->creation_reason : "");
    esafe(r.derived_from, sizeof(r.derived_from), in->derived_from ? in->derived_from : "");
    esafe(r.tags, sizeof(r.tags), in->tags ? in->tags : "");
    char red[EMBER_BODY_CAP];
    eredact_secrets(in->body, red, sizeof(red));
    esafe(r.body, sizeof(r.body), red);
    clean_field(r.derived_from);
    clean_field(r.tags);
    uint64_t now = enow_ms();
    r.created_ms = r.updated_ms = now;
    r.valid_from_ms = in->valid_from_ms;
    r.valid_until_ms = in->valid_until_ms;
    r.version = 1;
    if (in->id && in->id[0]) {
        if (sanitize_id(in->id, r.id, sizeof(r.id)) != 0) {
            if (err && err_cap) esafe(err, err_cap, "invalid_id");
            return -1;
        }
        if (efind(eng, r.id) >= 0) {
            if (err && err_cap) esafe(err, err_cap, "already_exists");
            return -1;
        }
    } else {
        uint64_t h = efnv64(r.body) ^ (now * 1099511628211ULL);
        snprintf(r.id, sizeof(r.id), "%s-%08llx", id_prefix(r.category), (unsigned long long)(h & 0xFFFFFFFFULL));
        while (efind(eng, r.id) >= 0) {
            h += 1;
            snprintf(r.id, sizeof(r.id), "%s-%08llx", id_prefix(r.category), (unsigned long long)(h & 0xFFFFFFFFULL));
        }
    }
    const char *subdir = lila_ember_category_dir(r.category);
    if (r.category == EMBER_CAT_TASKS)
        subdir = in->task_completed ? "tasks/completed" : "tasks/active";
    snprintf(r.path, sizeof(r.path), "%.360s/%.30s/%.55s.ember", eng->root, subdir, r.id);
    compute_hash(&r, r.content_hash);
    r.integrity_ok = 1;
    wal_append(eng, "PENDING", r.id);
    if (write_record_file(eng, &r) != 0) {
        if (err && err_cap) esafe(err, err_cap, "write_failed");
        return -1;
    }
    wal_append(eng, "COMMITTED", r.id);
    ereplace_or_add(eng, &r);
    if (out_id && id_cap) esafe(out_id, id_cap, r.id);
    return 0;
}

int lila_ember_update(LilaEmberEngine *eng, const char *id, const EmberPatch *p,
                      char *out_new_id, size_t new_id_cap, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    int idx = efind(eng, id);
    if (!eng || idx < 0 || !p) {
        if (err && err_cap) esafe(err, err_cap, "not_found");
        return -1;
    }
    EmberRecord old = eng->recs[idx];
    if (strcmp(old.status, "forgotten") == 0 || strcmp(old.status, "archived") == 0) {
        if (err && err_cap) esafe(err, err_cap, "inactive_record");
        return -1;
    }
    EmberRecord nr = old;
    memset(nr.id, 0, sizeof(nr.id));
    memset(nr.path, 0, sizeof(nr.path));
    nr.version = old.version + 1;
    esafe(nr.supersedes, sizeof(nr.supersedes), old.id);
    nr.superseded_by[0] = '\0';
    esafe(nr.parent_hash, sizeof(nr.parent_hash), old.content_hash);
    esafe(nr.status, sizeof(nr.status), "active");
    nr.created_ms = nr.updated_ms = enow_ms();
    nr.access_count = 0;
    nr.last_accessed_ms = 0;
    if (p->body && p->body[0]) {
        if (ehas_injection(p->body)) {
            if (err && err_cap) esafe(err, err_cap, "injection_suspected");
            return -1;
        }
        char red[EMBER_BODY_CAP];
        eredact_secrets(p->body, red, sizeof(red));
        esafe(nr.body, sizeof(nr.body), red);
    }
    if (p->tags) { esafe(nr.tags, sizeof(nr.tags), p->tags); clean_field(nr.tags); }
    if (p->verify && p->verify[0]) esafe(nr.verify, sizeof(nr.verify), p->verify);
    if (p->source_type && p->source_type[0]) esafe(nr.source_type, sizeof(nr.source_type), p->source_type);
    if (p->confidence >= 0.0f) nr.confidence = p->confidence;
    if (p->decay_rate >= 0.0f) nr.decay_rate = p->decay_rate;
    if (p->valid_until_ms) nr.valid_until_ms = p->valid_until_ms;
    uint64_t h = efnv64(nr.body) ^ (nr.created_ms * 1099511628211ULL) ^ (uint64_t)nr.version;
    snprintf(nr.id, sizeof(nr.id), "%s-%08llx", id_prefix(nr.category), (unsigned long long)(h & 0xFFFFFFFFULL));
    while (efind(eng, nr.id) >= 0) {
        h += 1;
        snprintf(nr.id, sizeof(nr.id), "%s-%08llx", id_prefix(nr.category), (unsigned long long)(h & 0xFFFFFFFFULL));
    }
    snprintf(nr.path, sizeof(nr.path), "%.360s/%.30s/%.55s.ember", eng->root,
             lila_ember_category_dir(nr.category), nr.id);
    nr.integrity_ok = 1;
    compute_hash(&nr, nr.content_hash);
    wal_append(eng, "PENDING", nr.id);
    if (write_record_file(eng, &nr) != 0) {
        if (err && err_cap) esafe(err, err_cap, "write_failed");
        return -1;
    }
    wal_append(eng, "COMMITTED", nr.id);
    /* mark old record superseded (front matter state transition, body/seal intact) */
    EmberRecord *oldp = &eng->recs[idx];
    esafe(oldp->superseded_by, sizeof(oldp->superseded_by), nr.id);
    esafe(oldp->status, sizeof(oldp->status), "superseded");
    oldp->updated_ms = nr.created_ms;
    (void)write_record_file(eng, oldp);
    ereplace_or_add(eng, &nr);
    if (out_new_id && new_id_cap) esafe(out_new_id, new_id_cap, nr.id);
    return 0;
}

static int set_status(LilaEmberEngine *eng, const char *id, const char *status) {
    int idx = efind(eng, id);
    if (idx < 0) return -1;
    EmberRecord *r = &eng->recs[idx];
    esafe(r->status, sizeof(r->status), status);
    r->updated_ms = enow_ms();
    return write_record_file(eng, r);
}

int lila_ember_deprecate(LilaEmberEngine *eng, const char *id, const char *reason) {
    (void)reason;
    return set_status(eng, id, "deprecated");
}
int lila_ember_archive(LilaEmberEngine *eng, const char *id) {
    return set_status(eng, id, "archived");
}
int lila_ember_forget(LilaEmberEngine *eng, const char *id) {
    return set_status(eng, id, "forgotten");
}
int lila_ember_delete_permanent(LilaEmberEngine *eng, const char *id, char *err, size_t err_cap) {
    int idx = efind(eng, id);
    if (idx < 0) {
        if (err && err_cap) esafe(err, err_cap, "not_found");
        return -1;
    }
    remove(eng->recs[idx].path);
    for (int i = idx; i + 1 < eng->count; ++i) eng->recs[i] = eng->recs[i + 1];
    eng->count--;
    wal_append(eng, "DELETED", id);
    return 0;
}

int lila_ember_history(const LilaEmberEngine *eng, const char *id,
                       char out_ids[][EMBER_ID_CAP], int max_ids) {
    if (!eng || !id || !out_ids || max_ids <= 0) return -1;
    char chain[32][EMBER_ID_CAP];
    int cn = 0;
    const EmberRecord *r = lila_ember_get(eng, id);
    if (!r) return -1;
    /* precede backwards to the oldest ancestor */
    while (r && r->supersedes[0] && cn < 32) {
        const EmberRecord *p = lila_ember_get(eng, r->supersedes);
        if (!p) break;
        r = p;
    }
    /* walk forward via superseded_by */
    while (r && cn < 32) {
        esafe(chain[cn++], EMBER_ID_CAP, r->id);
        if (!r->superseded_by[0]) break;
        r = lila_ember_get(eng, r->superseded_by);
    }
    int n = 0;
    for (int i = 0; i < cn && n < max_ids; ++i) esafe(out_ids[n++], EMBER_ID_CAP, chain[i]);
    return n;
}

/* ------------------------------------------------------------------ */
/* retrieval                                                          */
/* ------------------------------------------------------------------ */

static int tok_count(const char *text, const char *term) {
    int c = 0;
    size_t tl = strlen(term);
    if (tl == 0) return 0;
    for (const char *p = text; *p; ++p) {
        if (strncasecmp(p, term, tl) == 0 &&
            (p == text || !isalnum((unsigned char)p[-1])) &&
            !isalnum((unsigned char)p[tl])) { c++; p += tl - 1; }
    }
    return c;
}

static double verify_weight(const char *v) {
    if (strcmp(v, "verified") == 0 || strcmp(v, "user_confirmed") == 0) return 1.25;
    if (strcmp(v, "observed") == 0) return 1.0;
    if (strcmp(v, "unverified") == 0) return 0.55;
    if (strcmp(v, "stale") == 0) return 0.3;
    if (strcmp(v, "contradicted") == 0) return 0.15;
    return 0.6;
}

typedef struct { int idx; double score; } EHit;

static int ehit_cmp(const void *a, const void *b) {
    double x = ((const EHit *)a)->score, y = ((const EHit *)b)->score;
    if (x < y) return 1;
    if (x > y) return -1;
    return ((const EHit *)a)->idx - ((const EHit *)b)->idx;
}

int lila_ember_recall(LilaEmberEngine *eng, const EmberQuery *q, EmberHit *out, int max_out) {
    if (!eng || !q || !q->query || !q->query[0] || !out || max_out <= 0) return -1;
    char terms[16][24];
    int nt = 0;
    const char *p = q->query;
    while (*p && nt < 16) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        int l = 0;
        while (*p && isalnum((unsigned char)*p)) {
            if (l < 23) terms[nt][l++] = (char)tolower((unsigned char)*p);
            p++;
        }
        terms[nt][l] = '\0';
        if (l >= 2) nt++;
    }
    if (nt == 0) return 0;
    uint64_t now = q->now_ms ? q->now_ms : enow_ms();
    int limit = q->limit > 0 ? q->limit : 8;
    if (limit > max_out) limit = max_out;
    if (limit > EMBER_MAX_HITS) limit = EMBER_MAX_HITS;
    EHit cand[EMBER_MAX_HITS * 4];
    int nc = 0;
    for (int i = 0; i < eng->count; ++i) {
        EmberRecord *r = &eng->recs[i];
        if (!r->integrity_ok) continue;
        if (!strcmp(r->status, "forgotten") || !strcmp(r->status, "deprecated")) continue;
        if (!strcmp(r->status, "archived") && !q->include_archived) continue;
        if (!strcmp(r->status, "superseded") && !q->include_superseded) continue;
        if (strcmp(r->status, "active") != 0 && strcmp(r->status, "archived") != 0 &&
            strcmp(r->status, "superseded") != 0 &&
            strcmp(r->status, "interrupted") != 0 && strcmp(r->status, "completed") != 0) continue;
        if (q->category && (int)r->category != q->category) continue;
        if (q->room && q->room[0] && strcmp(r->room, q->room) != 0) continue;
        if (q->verify && q->verify[0] && strcmp(r->verify, q->verify) != 0) continue;
        if (r->valid_until_ms && now > r->valid_until_ms) continue;
        double score = 0.0;
        for (int t = 0; t < nt; ++t) {
            int h = tok_count(r->tags, terms[t]) * 3 + tok_count(r->id, terms[t]) * 2 + tok_count(r->body, terms[t]);
            if (h > 0) score += 1.0 + log(1.0 + (double)h);
        }
        if (score <= 0.0) continue;
        score *= (0.4 + (double)r->confidence) * verify_weight(r->verify);
        if (r->updated_ms && now > r->updated_ms) {
            double age_d = (double)(now - r->updated_ms) / 86400000.0;
            score *= 0.8 + 0.2 * exp(-age_d / 30.0);
        }
        if (r->decay_rate > 0.0f && r->last_accessed_ms && now > r->last_accessed_ms) {
            double days = (double)(now - r->last_accessed_ms) / 86400000.0;
            score *= exp(-(double)r->decay_rate * days / 365.0);
        }
        score *= 1.0 + 0.05 * log(1.0 + (double)r->access_count);
        if (nc < EMBER_MAX_HITS * 4) { cand[nc].idx = i; cand[nc].score = score; nc++; }
    }
    if (nc == 0) return 0;
    qsort(cand, (size_t)nc, sizeof(EHit), ehit_cmp);
    int outn = 0, used = 0;
    int max_tokens = q->max_tokens > 0 ? q->max_tokens : EMBER_TOKEN_CAP;
    for (int c = 0; c < nc && outn < limit; ++c) {
        EmberRecord *r = &eng->recs[cand[c].idx];
        EmberHit *h = &out[outn];
        memset(h, 0, sizeof(*h));
        esafe(h->id, sizeof(h->id), r->id);
        esafe(h->category, sizeof(h->category), lila_ember_category_name(r->category));
        esafe(h->memory_kind, sizeof(h->memory_kind), r->memory_kind);
        esafe(h->verify, sizeof(h->verify), r->verify);
        esafe(h->tags, sizeof(h->tags), r->tags);
        h->confidence = r->confidence;
        h->score = (float)cand[c].score;
        size_t so = 0;
        for (const char *b = r->body; *b && so + 1 < sizeof(h->snippet) && so < 260; ++b) {
            char ch = (*b == '\n' || *b == '\r' || *b == '\t') ? ' ' : *b;
            if (ch == ' ' && so > 0 && h->snippet[so - 1] == ' ') continue;
            h->snippet[so++] = ch;
        }
        h->snippet[so] = '\0';
        int cost = (int)(strlen(h->snippet) + 16) / 4 + 10;
        if (outn > 0 && used + cost > max_tokens) break;
        used += cost;
        r->access_count++;
        r->last_accessed_ms = now;
        outn++;
    }
    return outn;
}

/* Build a context block from recalled hits, optionally skipping transient
 * task-session records ("harness-current", category tasks). */
static int ember_block_filtered(LilaEmberEngine *eng, const char *query,
                                int max_tokens, char *out, size_t out_cap,
                                int skip_task_sessions) {
    if (!eng || !out || out_cap < 64) return -1;
    EmberQuery q;
    memset(&q, 0, sizeof(q));
    q.query = (query && query[0]) ? query : "context";
    q.category = 0;
    q.limit = 8;
    q.max_tokens = max_tokens > 0 ? max_tokens : 300;
    q.now_ms = enow_ms();
    EmberHit hits[EMBER_MAX_HITS];
    int n = lila_ember_recall(eng, &q, hits, EMBER_MAX_HITS);
    if (n < 0) n = 0;
    size_t o = (size_t)snprintf(out, out_cap, "[EMBER DIARIES] harness operational memory\n");
    int shown = 0;
    for (int i = 0; i < n && o + 300 < out_cap; ++i) {
        if (skip_task_sessions) {
            /* Task-state session snapshots mirror the live run, not durable
               knowledge; exclude them (and completed/interrupted task files). */
            if (strstr(hits[i].id, "harness-current") != NULL) continue;
            if (strcmp(hits[i].category, "tasks") == 0) continue;
            if (strstr(hits[i].snippet, "objective:") != NULL &&
                strstr(hits[i].snippet, "stage:") != NULL) continue;
        }
        o += (size_t)snprintf(out + o, out_cap - o, "- [%s | %s/%s | %s | conf=%.2f] %s\n",
                              hits[i].id, hits[i].category, hits[i].memory_kind,
                              hits[i].verify, (double)hits[i].confidence, hits[i].snippet);
        shown++;
    }
    if (shown == 0) { out[0] = '\0'; return 0; }
    return (int)o;
}

int lila_ember_context_block(LilaEmberEngine *eng, const char *query, int category,
                             int max_tokens, char *out, size_t out_cap) {
    if (category != 0) {
        /* Explicit category request (e.g. tasks) uses the unfiltered path. */
        if (!eng || !out || out_cap < 64) return -1;
        EmberQuery q;
        memset(&q, 0, sizeof(q));
        q.query = (query && query[0]) ? query : "context";
        q.category = category;
        q.limit = 8;
        q.max_tokens = max_tokens > 0 ? max_tokens : 300;
        q.now_ms = enow_ms();
        EmberHit hits[EMBER_MAX_HITS];
        int n = lila_ember_recall(eng, &q, hits, EMBER_MAX_HITS);
        if (n < 0) n = 0;
        size_t o = (size_t)snprintf(out, out_cap, "[EMBER DIARIES] harness operational memory\n");
        for (int i = 0; i < n && o + 300 < out_cap; ++i) {
            o += (size_t)snprintf(out + o, out_cap - o, "- [%s | %s/%s | %s | conf=%.2f] %s\n",
                                  hits[i].id, hits[i].category, hits[i].memory_kind,
                                  hits[i].verify, (double)hits[i].confidence, hits[i].snippet);
        }
        return (int)o;
    }
    return ember_block_filtered(eng, query, max_tokens, out, out_cap, 1);
}

int lila_ember_ambient_block(LilaEmberEngine *eng, const char *query,
                             int max_tokens, char *out, size_t out_cap) {
    return ember_block_filtered(eng, query, max_tokens, out, out_cap, 1);
}

/* ------------------------------------------------------------------ */
/* integrity, recovery, tasks                                         */
/* ------------------------------------------------------------------ */

int lila_ember_verify_integrity(LilaEmberEngine *eng, int *out_bad, int *out_checked) {
    if (!eng) return -1;
    int bad = 0, checked = 0;
    for (int i = 0; i < eng->count; ++i) {
        EmberRecord *r = &eng->recs[i];
        checked++;
        EmberRecord disk;
        int ok = 1;
        if (parse_record_file(r->path, &disk) != 0 || !disk.integrity_ok) ok = 0;
        char hex[65];
        compute_hash(r, hex);
        if (strcmp(hex, r->content_hash) != 0) ok = 0;
        r->integrity_ok = ok;
        if (!ok) bad++;
    }
    if (out_bad) *out_bad = bad;
    if (out_checked) *out_checked = checked;
    return 0;
}

int lila_ember_recover_interrupted(LilaEmberEngine *eng, int *out_moved) {
    if (!eng) return -1;
    int moved = 0;
    char adir[EMBER_PATH_CAP];
    snprintf(adir, sizeof(adir), "%.440s/tasks/active", eng->root);
    for (int i = 0; i < eng->count; ++i) {
        EmberRecord *r = &eng->recs[i];
        if (r->category != EMBER_CAT_TASKS || strcmp(r->status, "active") != 0) continue;
        size_t al = strlen(adir);
        if (strncmp(r->path, adir, al) != 0) continue;
        char oldpath[EMBER_PATH_CAP];
        esafe(oldpath, sizeof(oldpath), r->path);
        char np[EMBER_PATH_CAP];
        snprintf(np, sizeof(np), "%.390s/tasks/interrupted/%.60s.ember", eng->root, r->id);
        esafe(r->status, sizeof(r->status), "interrupted");
        r->updated_ms = enow_ms();
        esafe(r->path, sizeof(r->path), np);
        if (write_record_file(eng, r) == 0) {
            if (strcmp(oldpath, np) != 0) remove(oldpath);
            moved++;
        }
    }
    if (out_moved) *out_moved = moved;
    return 0;
}

int lila_ember_task_save(LilaEmberEngine *eng, const char *task_id, const char *objective,
                         const char *stage, const char *state_body, int completed) {
    if (!eng || !task_id || !task_id[0]) return -1;
    char sid[EMBER_ID_CAP];
    if (sanitize_id(task_id, sid, sizeof(sid)) != 0) return -1;
    char body[EMBER_BODY_CAP];
    snprintf(body, sizeof(body), "objective: %.300s\nstage: %.120s\n\n%.6000s",
             objective ? objective : "", stage ? stage : "", state_body ? state_body : "");
    /* replace an existing task file if present */
    int idx = efind(eng, sid);
    char oldpath[EMBER_PATH_CAP] = {0};
    if (idx >= 0) esafe(oldpath, sizeof(oldpath), eng->recs[idx].path);
    EmberInput in;
    memset(&in, 0, sizeof(in));
    in.id = sid;
    in.category = EMBER_CAT_TASKS;
    in.record_type = "session";
    in.memory_kind = "episodic";
    in.room = "task";
    in.source_type = "harness_derived";
    in.verify = "observed";
    in.body = body;
    in.task_completed = completed;
    in.confidence = 0.8f;
    char err[64] = {0};
    if (oldpath[0]) remove(oldpath);
    if (idx >= 0) { /* drop old entry so write can reuse id */
        for (int i = idx; i + 1 < eng->count; ++i) eng->recs[i] = eng->recs[i + 1];
        eng->count--;
    }
    char newid[EMBER_ID_CAP];
    int rc = lila_ember_write(eng, &in, newid, sizeof(newid), err, sizeof(err));
    if (rc == 0) {
        int ni = efind(eng, sid);
        if (ni >= 0) {
            if (completed) {
                EmberRecord *r = &eng->recs[ni];
                char np[EMBER_PATH_CAP];
                snprintf(np, sizeof(np), "%.390s/tasks/completed/%.60s.ember", eng->root, r->id);
                remove(r->path);
                esafe(r->path, sizeof(r->path), np);
                esafe(r->status, sizeof(r->status), "completed");
                (void)write_record_file(eng, r);
            }
        }
    }
    return rc;
}

int lila_ember_task_load(LilaEmberEngine *eng, const char *task_id, EmberRecord *out) {
    if (!eng || !task_id || !out) return -1;
    char sid[EMBER_ID_CAP];
    if (sanitize_id(task_id, sid, sizeof(sid)) != 0) return -1;
    const EmberRecord *r = lila_ember_get(eng, sid);
    if (!r) return -1;
    *out = *r;
    return 0;
}
